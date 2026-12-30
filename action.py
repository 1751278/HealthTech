import threading
import time
import sounddevice as sd
import soundfile as sf
from ultralytics import engine
import cv2
import numpy as np
import trajectory_helper as traj_helper
import time

class Action:
    def __init__(self):
        self.llm_dict = None
        self.action_type = None
        self.starting_heading_degrees = None
        self.heading_degrees = None
        self.start_time = None
        self.action_state = "done"  # Can be "in_progress" or "done"
        self.recall_self = False
        #tracking
        self.bounding_box = None
        self.is_tracking = False
        self.track_id = None #Tuple (class_id, track_id)
        self.stop = False

        #search
        self.search_objects = None
        self.yoloE = None 
        self.floor_seg = None
        self.detected = [False, 0] #(is something detected, class, num frames detected)
        self.search_id = None #(<class_id>, <track_id>), stores this to track this specific object during search
        self.lost = 0 # Number of frames since the object was last detected
        self.search_turning = [False, 0, None] #first value is whether to turn to search and second number is number of frames since turn begin third is direction to turn
        self.traj_angle = 0
        self.seg_angle = 0

        self.modified_frame = None
        try:
            self.tracker = cv2.legacy.TrackerCSRT_create()
        except AttributeError:
            self.tracker = cv2.TrackerCSRT_create()
    
    def speak_worker(self, file):
        data, fs = sf.read(file)
        sd.play(data, fs)
        sd.wait()
        return

    def speak_non_blocking(self, file):
        """Starts a new thread to speak without blocking the main program."""
        thread = threading.Thread(target=self.speak_worker, args=(file,), daemon=True)
        thread.start()

    #Any time LLM calls for a new action call this function
    def update_action(self, llm_dict, heading_degrees, frame, max_size, resize_func, yoloE, track_objects = ()):
        self.llm_dict = llm_dict
        self.action_type = llm_dict["action"]
        self.starting_heading_degrees = heading_degrees
        self.heading_degrees = heading_degrees
        self.start_time = None
        self.action_state = "in_progress"  # Reset action state when updating
        if self.action_type == "turn":
            self.speak_non_blocking("SoundAssets/turn.mp3")

        self.max_size = max_size  # Store the max_size for later use in tracking   
        self.resize_func = resize_func  # Store the resize function for later use in tracking 
        h, w = frame.shape[:2]
        self.scale_back = max(h, w)/self.max_size
        if self.action_type == "target":
            self.yoloE = yoloE
            self.yoloE.set_classes(["door", "doorway", "door frame", "open door", "open doorway", "portal", "open floor"])
            results = self.get_yolo_results(self.yoloE.track(frame, verbose=False), (frame.shape[0], frame.shape[1]))
            current_boxes = [(result['class_id'], result['track_id'], result['bbox']) for result in results]

            self.speak_non_blocking("SoundAssets/go_to_target.mp3")
            if track_objects == []:
                print("Error: No track objects provided in action.py., tracked_objects: ", track_objects)
                self.reset()
                return
            self.track_id_old = self.lookup_id_by_bbox(self.llm_dict["bbox"], track_objects[0], self.scale_back)#only scales the llm bbox
            curr_box = next((item for item in track_objects[1] if item[1] == self.track_id_old[2]), None)# get the box that matches with orignal box
            self.track_id = self.lookup_id_by_bbox(curr_box[2], current_boxes, 1.0)#get new id of box 

            if self.track_id == None:
                check_bbox = self.llm_dict["bbox"]

                check_bbox = self.resize_func(check_bbox[0], check_bbox[1], check_bbox[2], check_bbox[3], self.scale_back)
                print("Error: Could not find track ID for the given bounding box in action.py. Bounding box:", check_bbox, " tracked_objects:", track_objects)
                self.reset() #Something went wrong, likely the LLM provided an invalid bounding box
                return
        if self.action_type == "straight":
            self.speak_non_blocking("SoundAssets/now_exploring.mp3")
            self.search_objects = llm_dict['search']
            self.yoloE = yoloE
            self.search_objects.insert(0, 'open floor')# adding open floor to search space to help with navigation
            self.yoloE.set_classes(self.search_objects)
    def turn(self):
        #Determine the direction to turn based on the heading_degrees and the action specified in llm_dict
        target_direction = self.starting_heading_degrees + self.llm_dict["angle"]
        turn_error = target_direction - self.heading_degrees
        #print(turn_error)
        if abs(turn_error)%360 < 8:  # If the error is less than 8 degrees, consider it done
            if self.start_time is None:
                self.start_time = time.time()  # Start the timer
            if self.timer(3):  # Wait for 3 seconds to ensure stability
                self.reset()
                self.start_time = None  # Reset the timer for future actions
        return turn_error
    
    def lookup_id_by_bbox(self, check_bbox, tracked_objects, scale):
        for class_id, track_id, bbox in tracked_objects:
            check_bbox = check_bbox
            check_bbox = self.resize_func(check_bbox[0], check_bbox[1], check_bbox[2], check_bbox[3], scale)
            # compare the resized bounding box with the tracked object's bounding box but within a little tolerance
            tolerance = 25  # Define a small tolerance for comparison
            if all(abs(bbox[i] - check_bbox[i]) <= tolerance for i in range(4)):
                return (bbox, class_id, track_id) #If they match, return the ids needed for tracking
        return None
    
    def track(self, frame, depth_direction, confidence_thresh=0.2, steer_sensitivity=0.8):
        self.modified_frame = frame.copy()
        #track object and go to object based on bounding box
        results = self.get_yolo_results(self.yoloE.track(frame, verbose=False), (frame.shape[0], frame.shape[1]))
        detections = ()
        
        found_object = False #Have we found the object we are searching for
        self.floor_seg = None
        for detection in results:
            if detection['class_name'] == "open floor" and detection['confidence'] > confidence_thresh-0.2:
                self.floor_seg = detection['mask']
                self.modified_frame = self.apply_mask(self.modified_frame, detection)

            elif detection['confidence'] > confidence_thresh:

                if self.track_id[2] == detection['track_id']: #If this is the object we are tracking, store it for calculations
                    self.lost = 0 # Reset the lost counter when the object is found
                    found_object = True
                    detections = (detection['class_name'], detection['bbox'])
                    self.modified_frame = self.apply_bbox(self.modified_frame, detection['bbox'], f"{detection['class_name']} {detection['track_id']}", color1=(0, 255, 0)) #Distinguish it
                else: #Everything else is ignored, but displayed
                    self.modified_frame = self.apply_bbox(self.modified_frame, detection['bbox'], f"{detection['class_name']} {detection['track_id']}")

                if detections:
                    self.detected[1]+=1#add to total detection count
                else:
                    self.detected = [False, 0]
        if not found_object:
            self.lost += 1
            if self.lost > 30: # If the object has been lost for more than 30 frames, reset the search
                self.reset()
                return 0 # Return a default value when the object is lost for too long
        
        if detections:
            bbox = detections[1]
            bbox_center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))
            frame_center = (frame.shape[1] // 2, frame.shape[0] // 2)
            direction_error = (bbox_center[0] - frame_center[0]) * steer_sensitivity
            #when there is still distance between the object and you go foward and towards object
            if self.floor_seg is not None:
                self.seg_angle = traj_helper.find_best_navigation_direction(frame, self.floor_seg, direction_error, depth_direction, prev_angle = self.seg_angle, min_ray_length=100)
                print(self.seg_angle)
                if self.seg_angle:# make sure the seg angle and direction error match
                    self.stop = False
                    self.start_time = None
                    return self.seg_angle
            #when no floor is detected just turn towards the object
            if self.detected[1] > 10 and (self.seg_angle is None or self.floor_seg is None) and not self.stop:
                self.speak_non_blocking("SoundAssets/stop_and_turn.mp3")
                time.sleep(1)
                self.stop = True
            # when direction error is within tolerance start the timer to stabalize
            if self.stop == True and abs(direction_error) < 30:
                if self.start_time is None:
                    self.start_time = time.time()  # Start the timer
                if self.timer(3):  # Wait for 3 seconds to ensure stability
                    self.reset()
                    self.start_time = None  # Reset the timer for future actions

            return direction_error

        print("No object detected")
        return None # Return a default value when no object is detected
        
    def search(self, frame, trajectory, depth_direction, confidence_thresh=0.6, detect_num_frame_thresh=10, turn_sensitivity=0.8):
        self.modified_frame = frame.copy()
        h, w = frame.shape[:2]
        results = self.yoloE.track(frame, verbose=False)
        result_dict = self.get_yolo_results(results, (h,w))
        self.floor_seg = None
        detections = ()

        found_object = False #Have we found the object we are searching for
        for detection in result_dict:
            if detection['class_name'] == "open floor" and detection['confidence'] > confidence_thresh-0.4:
                self.floor_seg = detection['mask']
                self.modified_frame = self.apply_mask(self.modified_frame, detection)

            elif detection['confidence'] > confidence_thresh:
                
                if self.search_id is None:
                    self.search_id = (detection['class_id'],detection['track_id']) #Store first object detected during search


                if self.search_id == (detection['class_id'],detection['track_id']): #If this is the object we are searching for, store it for calculations
                    self.lost = 0 # Reset the lost counter when the object is found
                    found_object = True
                    detections = (detection['class_name'], detection['bbox'])
                    self.modified_frame = self.apply_bbox(self.modified_frame, detection['bbox'],f"{detection['class_name']} {detection['track_id']}", color1=(0, 255, 0)) #Distinguish it
                else: #Everything else is ignored, but displayed
                    self.modified_frame = self.apply_bbox(self.modified_frame, detection['bbox'], f"{detection['class_name']} {detection['track_id']}")

                if detections:
                    self.detected[1]+=1#add to total detection count
                else:
                    self.detected = [False, 0]
        if not found_object and self.search_id is not None:
            self.lost += 1
            if self.lost > 10: # If the object has been lost for more than 10 frames, reset the search
                self.search_id = None
                return 0 # Return a default value when the object is lost for too long
        # When something is detected turn towards it 
        if self.detected[1]>detect_num_frame_thresh  and detections:
            if self.detected[0] == False:
                self.start_time = None# reset timer in case it is still counting
                self.speak_non_blocking("SoundAssets/turn.mp3")
            self.detected[0] = True
            bbox = np.array(detections[1])
            box_center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))
            frame_center = (w//2, h//2)
            diff = box_center[0] - frame_center[0]

            if self.floor_seg is not None:
                self.seg_angle = traj_helper.find_best_navigation_direction(frame, self.floor_seg, diff*turn_sensitivity, depth_direction, prev_angle = self.seg_angle, min_ray_length=100)
                if self.seg_angle is not None:
                    return self.seg_angle

            if abs(diff)<20:
                if self.start_time is None:
                    self.start_time = time.time()  # Start the timer
                if self.timer(3):  # Wait for 3 seconds to ensure stability
                    self.reset()
                    self.start_time = None  # Reset the timer for future actions

            return abs(diff)/diff * 90

        #If no floor then turn to look around
        if self.floor_seg is None:
            self.search_turning[0] = True
            if self.search_turning[1] == 10:
                pass
                #self.speak_non_blocking("SoundAssets/turn.mp3")
            self.search_turning[1] += 1
            if self.search_turning[2] is None:
                self.search_turning[2] = abs(depth_direction)/depth_direction * 90
                return abs(depth_direction)/depth_direction * 90
            else:
                return self.search_turning[2]
            
        else: #find best direction to go in 
            self.traj_angle = traj_helper.find_best_traj_angle(trajectory, self.heading_degrees, prev_angle = self.traj_angle)
            self.seg_angle = traj_helper.find_best_navigation_direction(frame, self.floor_seg, (-self.traj_angle+(self.heading_degrees-90))%360, depth_direction, prev_angle = self.seg_angle)
            #print(self.traj_angle-(self.heading_degrees-90))
            if self.seg_angle is not None:
                if self.search_turning[0]==True:
                    pass
                    #self.speak_non_blocking("SoundAssets/now_exploring.mp3")
                self.search_turing = [False, 0, None]
                return self.seg_angle
            else:
                self.search_turning[0] = True
                if self.search_turning[1] == 10:
                    pass
                    #self.speak_non_blocking("SoundAssets/turn.mp3")
                self.search_turning[1] += 1
                if self.search_turning[2] is None:
                    self.search_turning[2] = abs(depth_direction)/depth_direction * 90
                    return abs(depth_direction)/depth_direction * 90
                else:
                    return self.search_turning[2]

    def timer(self, duration):
        #Simple timer function to check if the specified duration has passed
        current_time = time.time()
        print(current_time - self.start_time)
        if (current_time - self.start_time) >= duration:
            return True
        return False

    def get_action_state(self):
        return self.action_state #returns if action is done or in progress
    
    def get_update_dir(self, frame, heading_degrees, trajectory, depth_direction):
            self.heading_degrees = heading_degrees
            if self.action_type == "turn":
                turn_angle = self.turn()
                return frame, max(-90, min(90, turn_angle))
            if self.action_type == "target":
                direction_error = self.track(frame, depth_direction)
                if direction_error is None:
                    return self.modified_frame, direction_error
                else:
                    return self.modified_frame, max(-90, min(90, direction_error))
            if self.action_type == "straight":
                best_angle = self.search(frame, trajectory, depth_direction)
                return self.modified_frame, best_angle

    # parse through yolo e results
    def get_yolo_results(self, detections, dim):
        h, w = dim

        if not detections:
            return []

        for detection in detections:
            if "mask" not in detection:
                continue

            # Convert segmentation mask into a clean polygon
            mask = detection["mask"]

            # Wrapper returns the raw mask as a numpy array
            clean_mask = mask.astype(np.uint8) * 255

            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (5, 5)
            )
            clean_mask = cv2.morphologyEx(
                clean_mask, cv2.MORPH_OPEN, kernel
            )
            clean_mask = cv2.morphologyEx(
                clean_mask, cv2.MORPH_CLOSE, kernel
            )

            contours, _ = cv2.findContours(
                clean_mask, cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                biggest_contour = max(
                    contours, key=cv2.contourArea
                )

                epsilon = 0.002 * cv2.arcLength(
                    biggest_contour, True
                )
                approx = cv2.approxPolyDP(
                    biggest_contour, epsilon, True
                )

                if len(approx) >= 3:
                    detection["mask"] = approx.reshape(
                        -1, 2
                    ).astype(np.float32)

        return detections

    def apply_mask(self, frame, result):
        x1, y1, x2, y2 = map(int, result['bbox'])
        contour = result['mask'].astype(np.int32).reshape(-1, 1, 2)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [contour], color=(0, 255, 0))  # Green mask
        frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
        cv2.putText(frame, result['class_name'], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return frame
    def apply_bbox(self, frame, bbox, class_name, color1=(255, 0, 0)):
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color=color1, thickness=2)  # Blue box
        cv2.putText(frame, class_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color1, 2)
        return frame
    def recall(self): #Should we recall the llm?
        v =  self.recall_self
        self.recall_self = False
        return v
    def reset(self): #Should just reset everything
        self.recall_self = True
        self.action_state = "done"
        #tracking
        self.bounding_box = None
        self.is_tracking = False
        self.track_id = None #Tuple (class_id, track_id)
        self.stop = False
        #search
        self.search_objects = None
        self.yoloE = None 
        self.floor_seg = None

        self.detected = [False, 0] #(is something detected, class, num frames detected)
        self.search_id = None #(<class_id>, <track_id>), stores this to track this specific object during search
        self.lost = 0
        self.search_turning = [False, 0, None] #first value is whether to turn to search and second number is number of frames since turn begin
        self.traj_angle = 0

