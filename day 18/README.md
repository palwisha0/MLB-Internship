
What are Image Features?

• Keypoints (Interest Points): Specific locations in an image that stand out—such as corners, edges, or blobs—which can be reliably found even if the image is rotated, resized, or slightly distorted.
• Descriptors: A numerical vector (fingerprint) that describes the visual patch around a keypoint so it can be compared and matched with keypoints in another image.

Feature Detection Algorithms


Method	Key Strengths	Limitations	When to Use
Harris Corner Detection	Fast and simple; finds corners where intensity changes sharply in multiple directions.	Not scale-invariant (fails if you zoom in/out); only detects corners, no descriptors.	Basic corner detection when camera distance/scale stays constant.
SIFT (Scale-Invariant Feature Transform)	Highly accurate; invariant to scale, rotation, and lighting changes.	Computationally heavy (slower).	High-precision tasks like 3D reconstruction or offline panorama stitching.
ORB (Oriented FAST and Rotated BRIEF)	Very fast, free/open-source, rotation-invariant, and lightweight.	Slightly less accurate than SIFT under extreme scale/perspective changes.	Real-time applications, mobile devices, SLAM, and video tracking.

Feature Detection AlgorithmsExport to Sheets

Feature Matching & Filtering

• Brute-Force (BF) Matcher: Compares the descriptor of every feature in Image 1 against every feature in Image 2 using a distance metric (Hamming distance for ORB, Euclidean/L2 distance for SIFT) and returns the closest match.
• KNN Matcher (knnMatch): Finds the k best matches (usually k=2) for each descriptor.
• Good Match Filtering (Lowe's Ratio Test): Compares the closest match distance (m) to the second-closest match distance (n). If m.distance < 0.75 * n.distance, the match is considered distinct and reliable, filtering out false positives.