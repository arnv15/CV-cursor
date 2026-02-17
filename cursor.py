import cv2 
import math
import mediapipe
import pyautogui

mp_drawing = mediapipe.solutions.drawing_utils
mp_drawing_styles = mediapipe.solutions.drawing_styles
mp_hands = mediapipe.solutions.hands


SENSATIVITYX = 2000
SENSATIVITYY = 2000
DEADZONE = 0.002
ALPHA = 0.4
PINCH = 0.07
OFFLIMIT = 0.074

class CursorState:
    def __init__(self):
        self.sensativity_x = SENSATIVITYX       
        self.sensativity_y = SENSATIVITYY
        self.deadzone = DEADZONE
        self.alpha = ALPHA

        self.left_click = False
        self.right_click = False

        self.prev = None
        self.last_dx = 0
        self.last_dy = 0
        self.enabled = True


    def reset(self):
        self.prev = None
        self.last_dx = 0
        self.last_dy = 0
        self.left_click = False
        self.right_click = False

def dist(a,b):
    return math.sqrt(
        (a.x - b.x)**2 +
        (a.y - b.y)**2 +
        (a.z - b.z)**2
    )

# Return specific normalized coordinates for palm
def handTracking(hands, frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)


    if results.multi_hand_landmarks:
    #     # print(f"Multi Hand Output: {results.multi_handedness}")
    #     for hand_landmarks in results.multi_hand_landmarks:
    #         mp_drawing.draw_landmarks(
    #             image=frame,
    #             landmark_list=hand_landmarks,
    #             connections=mp_hands.HAND_CONNECTIONS,
    #             landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
    #             connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style()
    #         )

        hand_landmarks = None
        for i in range(len(results.multi_hand_landmarks)):
            handedness = results.multi_handedness[i].classification[0].label
            if handedness == "Left":
                hand_landmarks = results.multi_hand_landmarks[i]
                break

        if hand_landmarks is None:
            return {"present": False}

        wrist = hand_landmarks.landmark[0]
        middle_mcp = hand_landmarks.landmark[9]

        
        scale = dist(wrist, middle_mcp)

        if scale < 1e-6:
            return {"present": False}

        normalized = []
        for lm in hand_landmarks.landmark:
            x = (lm.x - wrist.x) / scale
            y = (lm.y - wrist.y) / scale
            z = (lm.z - wrist.z) / scale

            if handedness == "Left":
                x = -x
            
            normalized.append((x, y, z))

        palm_x = (hand_landmarks.landmark[0].x + hand_landmarks.landmark[5].x + hand_landmarks.landmark[17].x) / 3
        palm_y = (hand_landmarks.landmark[0].y + hand_landmarks.landmark[5].y + hand_landmarks.landmark[17].y) / 3

        return {
            "present": True,
            "palm": (palm_x, palm_y),
            "thumb_tip": hand_landmarks.landmark[4],
            "index_tip": hand_landmarks.landmark[8],
            "index_mcp": hand_landmarks.landmark[5],
            "index1": hand_landmarks.landmark[6],
            "ring_mcp": hand_landmarks.landmark[13],
            "ring1": hand_landmarks.landmark[14],
            "middle_tip": hand_landmarks.landmark[12],
            
        }

    else:
        return {"present": False}
        
# Move cursor
def handCursor(data, state):
    off_val1 = dist(data["ring_mcp"], data["ring1"])
    off_val2 = dist(data["index_mcp"], data["index1"])
    # print(off_val)

    if off_val1 < OFFLIMIT and off_val2 < OFFLIMIT:
        state.enabled = False
    else:
        state.enabled = True

    # 
    if not state.enabled:
        return
    
    if state.prev is None:
        state.prev = data["palm"]
        return
    
    prev_x, prev_y = state.prev

    dx = data["palm"][0] - prev_x
    dy = data["palm"][1] - prev_y

    dx = -dx

    if abs(dx) < state.deadzone:
        dx = 0
    if abs(dy) < state.deadzone:
        dy = 0

    dx *= state.sensativity_x
    dy *= state.sensativity_y

    dx = state.alpha * dx + (1 - state.alpha) * state.last_dx
    dy = state.alpha * dy + (1 - state.alpha) * state.last_dy

    state.last_dx = dx
    state.last_dy = dy
    state.prev = (data["palm"][0], data["palm"][1])

    pyautogui.moveRel(dx, dy)

    # Left Click
    lclick = dist(data["thumb_tip"], data["index_tip"]) 
    if lclick < PINCH:
        if not state.left_click:
            pyautogui.click(button="left")
            state.left_click = True
    else: 
        state.left_click = False
    
    # Right Click
    rclick = dist(data["thumb_tip"], data["middle_tip"]) 
    # print(rclick)
    if rclick < PINCH:
        if not state.right_click:
            pyautogui.click(button="right")
            state.right_click = True
    else: 
        state.right_click = False


cam = cv2.VideoCapture(index=0)
state = CursorState()
hands = mp_hands.Hands(
        model_complexity=0,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
        )

while cam.isOpened():
    success, frame = cam.read()
    if not success:
        continue

    
    data = handTracking(hands, frame)
    cv2.imshow("Hand Tracking", cv2.flip(frame, 1))

    if data["present"]:
        handCursor(data, state)

    else:
        state.reset()


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cam.release()