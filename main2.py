import pygame
import cv2
import mediapipe as mp
import random

# Initialize pygame
pygame.init()
WIDTH, HEIGHT = 500, 600
win = pygame.display.set_mode((WIDTH*2, HEIGHT))  # split screen
pygame.display.set_caption("Gesture Driving Game with Face Feed")

# Load images
car_img = pygame.image.load(
    "flames/vecteezy_car-cartoon-porsche-3d-render-png_20000372.png")
car_img = pygame.transform.scale(car_img, (50, 80))

road_img = pygame.image.load("flames/images.png")
road_img = pygame.transform.scale(road_img, (WIDTH, HEIGHT))

obstacle_img = pygame.image.load(
    "flames/vecteezy_car-cartoon-porsche-3d-render-png_20000362.png")
obstacle_img = pygame.transform.scale(obstacle_img, (50, 80))

# Game variables
car_x = WIDTH//2 - 25
car_y = HEIGHT - 100
obstacles = []
score = 0
clock = pygame.time.Clock()

road_y = 0
road_speed = 5
obstacle_speed = 10

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)


def detect_gesture(hand_landmarks, w):
    """Use fingertip for steering, fist for brake"""
    cx = int(hand_landmarks.landmark[8].x * w)  # index fingertip
    tips = [8, 12, 16, 20]
    mcps = [5, 9, 13, 17]
    open_count = sum(1 for tip, mcp in zip(tips, mcps)
                     if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[mcp].y)
    return cx, open_count


running = True
while running:
    clock.tick(30)

    # --- Webcam feed (left side) ---
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (WIDTH, HEIGHT))  # resize for performance
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    brake = False
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            cx, open_count = detect_gesture(hand_landmarks, w)
            car_x = max(0, min(WIDTH-50, cx-25))  # steer by fingertip
            if open_count == 0:  # fist → brake
                brake = True
            mp_draw.draw_landmarks(frame, hand_landmarks,
                                   mp_hands.HAND_CONNECTIONS)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_surface = pygame.surfarray.make_surface(frame_rgb.swapaxes(0, 1))

    # --- Driving game (right side) ---
    game_surface = pygame.Surface((WIDTH, HEIGHT))
    current_road_speed = (road_speed if not brake else 2)  # brake slows road
    game_surface.blit(road_img, (0, road_y))
    game_surface.blit(road_img, (0, road_y - HEIGHT))
    road_y += current_road_speed
    if road_y >= HEIGHT:
        road_y = 0

    if random.randint(0, 20) == 0:
        ox = random.randint(0, WIDTH-50)
        obstacles.append(pygame.Rect(ox, -80, 50, 80))
    if len(obstacles) > 20:  # cap obstacle list
        obstacles = obstacles[-20:]

    for obs in obstacles[:]:
        obs.y += (obstacle_speed if not brake else 3)
        game_surface.blit(obstacle_img, (obs.x, obs.y))
        if obs.colliderect(pygame.Rect(car_x, car_y, 50, 80)):
            font = pygame.font.SysFont(None, 60)
            text = font.render("GAME OVER", True, (255, 255, 255))
            game_surface.blit(text, (WIDTH//2-120, HEIGHT//2))
            running = False
        if obs.y > HEIGHT:
            obstacles.remove(obs)
            score += 1

    game_surface.blit(car_img, (car_x, car_y))
    font = pygame.font.SysFont(None, 30)
    score_text = font.render(f"Score: {score}", True, (255, 255, 255))
    game_surface.blit(score_text, (10, 10))
    if brake:
        brake_text = font.render("BRAKE!", True, (255, 255, 0))
        game_surface.blit(brake_text, (WIDTH//2-60, 40))

    # --- Combine both surfaces ---
    win.blit(frame_surface, (0, 0))          # left side: webcam feed
    win.blit(game_surface, (WIDTH, 0))       # right side: driving game

    pygame.display.update()

    # Quit
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

cap.release()
pygame.quit()
