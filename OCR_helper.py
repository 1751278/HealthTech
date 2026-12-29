#################
# OCR_helper.py
# Created by Ethan Chan December 29 2026
# Last Updated: December 29 2026
# Description: This is much the same as liveOCR.py but is not intended for continous live feed, but rather for processing individual frames or images as needed.
# Notes:
#
# TODO:
# - 
#################


import time
import cv2
import easyocr


class OCRWorker:

    """
    This handles OCR for individual frames or images.
    - submit() hands over a new frame to be processed
    - get_results() retrieves the latest OCR results
    Only keeps results above a confidence threshold.
    """
    def __init__(self, reader = easyocr.Reader(['en'], gpu=True, quantize=False), thresh=0.35, debug=False): 
        self.reader = reader              # the OCR reader
        self.thresh = thresh              # only keep results we're at least this confident about
        self.latest_frame = None          # newest frame waiting to be read
        self.latest_results = []          # newest text/boxes we found
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.debug = debug
    def _preprocess(self, frame):
                
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self.clahe.apply(gray)
        return gray
 
    def submit(self, frame):
        """Main loop calls this to hand over a new frame to read."""
        if frame is None:
            print("CRITICAL ERROR: Submitted frame is None in OCRWorker.submit()")
            return None
        if self.debug:
            print("Submitting new frame for OCR processing.")
            prev_time = time.perf_counter()
        self.latest_frame = frame
        frame = self.latest_frame
        self.latest_frame = None  # clear it so we don't read the same frame twice




        # This is the slow part — actually finding + reading the text
        preds = self.reader.readtext(
            self._preprocess(frame),
            decoder="greedy",
            canvas_size=640,
            mag_ratio=1.5,
            batch_size=4,
            workers=0,
            link_threshold=0.5,   # lower = less likely to chop words into pieces
        )
        # toss out low-confidence junk before saving the results
        if self.debug:
            print(f"OCR processing took {time.perf_counter() - prev_time:.4f} seconds")
            print(f"Number of OCR results above threshold: {len([p for p in preds if p[2] > self.thresh])}")
            
        self.latest_results = [p for p in preds if p[2] > self.thresh]
        return self.latest_results
    def points_to_bbox(self, points): #takes a set of points from an ocr read and converts them to a bounding box
        x1 = min(p[0] for p in points)
        x2 = max(p[0] for p in points)
        y1 = min(p[1] for p in points)
        y2 = max(p[1] for p in points)

        return [int(x1), int(x2), int(y1), int(y2)]
    #Partly redundant, but useful if you want to check the latest results without submitting a new frame
    def get_results(self):
        return self.latest_results