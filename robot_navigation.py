from navigation import load_mono_audio, SpatialPanner, navigate
import serial
import time
import traceback

AUDIO_PATH = "SoundAssets/jazz.mp3"
SAMPLE_RATE = 48000
# calling the function

# always turn on and connect robot to computer before running this code!!
COM = "COM3"
ser = serial.Serial(port=COM, baudrate=115200, timeout=1)
time.sleep(2)

if __name__ == "__main__":
    #starts callback audio stream for non-blocking sound playback
    mono_clip = load_mono_audio(AUDIO_PATH, SAMPLE_RATE)
    spatial_audio = SpatialPanner(mono_clip)
    try:
        for direction in navigate(spatial_audio):
            if direction is None:
                ser.write(("stop" + "\n").encode("utf-8"))
            else:
                ser.write((str(int(direction)) + "\n").encode("utf-8"))

            #no debug from esp32 for now
            '''
            ser.reset_input_buffer()
            raw_data = ser.readline()
            if raw_data:
                # Decode bytes into a standard string and strip whitespace
                text = raw_data.decode('utf-8', errors='ignore').strip()
                print(f"Received: {text}")
            '''

    except Exception:
        traceback.print_exc()
    finally:
        ser.close()
        print("serial closed")