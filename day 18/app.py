import cv2
import numpy as np
import gradio as gr

def match_features(img1, img2, max_features, ratio_thresh):
    if img1 is None or img2 is None:
        return None, "Please upload both images."

    # Convert RGB (Gradio format) to Grayscale
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)

    # Initialize ORB detector
    orb = cv2.ORB_create(nfeatures=int(max_features))
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return None, "Could not detect enough features in one or both images."

    # KNN Matcher with Hamming Distance (standard for ORB)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn_matches = bf.knnMatch(des1, des2, k=2)

    # Filter good matches using Lowe's Ratio Test
    good_matches = []
    for match_pair in knn_matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

    # Sort good matches by distance
    good_matches = sorted(good_matches, key=lambda x: x.distance)

    # Draw matches on RGB images
    matched_vis = cv2.drawMatches(
        img1, kp1,
        img2, kp2,
        good_matches, None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    stats = (
        f"### Matching Summary\n"
        f"- **Keypoints in Image 1:** {len(kp1)}\n"
        f"- **Keypoints in Image 2:** {len(kp2)}\n"
        f"- **Good Matches Found:** {len(good_matches)}"
    )

    return matched_vis, stats

with gr.Blocks(title="Image Feature Matching System") as demo:
    gr.Markdown("# 🔍 ORB Image Feature Matching System")
    gr.Markdown("Upload two images of the same object, building, book cover, or landmark from different angles to detect and match keypoints.")

    with gr.Row():
        input_img1 = gr.Image(label="Image 1 (Reference)", type="numpy")
        input_img2 = gr.Image(label="Image 2 (Target)", type="numpy")

    with gr.Row():
        max_feat_slider = gr.Slider(minimum=100, maximum=2000, value=500, step=100, label="Max ORB Keypoints")
        ratio_slider = gr.Slider(minimum=0.5, maximum=0.95, value=0.75, step=0.05, label="Lowe's Ratio Threshold (Lower = Stricter)")

    match_btn = gr.Button("Match Features", variant="primary")

    output_image = gr.Image(label="Matched Features Output")
    output_stats = gr.Markdown()

    match_btn.click(
        fn=match_features,
        inputs=[input_img1, input_img2, max_feat_slider, ratio_slider],
        outputs=[output_image, output_stats]
    )

if __name__ == "__main__":
    demo.launch()
