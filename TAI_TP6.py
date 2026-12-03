# =============================================================================
#  USTHB - Faculté d'Informatique        Module : Traitement et Analyse d'Images
#  M1 IV                                 Série TP N° 6  (Features : SIFT)
#
#  File : TAI_TP6.py
#
#  GOAL OF THE TP
#  --------------
#  Find a "model" object (obj.jpg : Magritte's pipe painting) inside a bigger
#  "scene" photo (sce.jpg : a woman looking at the same painting in a museum).
#
#  The object in the scene is:
#     - smaller (different SCALE),
#     - seen from a slightly different viewpoint (small ROTATION / perspective),
#     - under different lighting (museum light, purple wall, glass reflections).
#  So we can NOT simply compare pixels (template matching would fail).
#  Instead we use LOCAL FEATURES: SIFT.
#
#  PIPELINE
#  --------
#     1. Read both images in grayscale.
#     2. DETECT SIFT keypoints in each image        -> sift.detect()
#     3. DRAW the keypoints                          -> cv2.drawKeypoints()
#     4. DESCRIBE each keypoint (128-D vector)       -> sift.compute()
#     5. MATCH the descriptors object <-> scene      -> BFMatcher.knnMatch()
#        + filter bad matches with Lowe's ratio test
#     6. DRAW the matches                            -> cv2.drawMatchesKnn()
#
#  Run :  python TAI_TP6.py   (obj.jpg and sce.jpg must be in the same folder)
# =============================================================================

# -----------------------------------------------------------------------------
# 0) IMPORTS
# -----------------------------------------------------------------------------
import cv2 as cv                  # OpenCV : SIFT, matching, drawing
import numpy as np                # arrays (images are numpy arrays in OpenCV)
import matplotlib.pyplot as plt   # display the results
import os

# Work in the folder of this script so relative image paths always work,
# even if the script is launched from another directory (VS Code / PyCharm).
os.chdir(os.path.dirname(os.path.abspath(__file__)))


# -----------------------------------------------------------------------------
# 1) READ THE TWO IMAGES IN GRAYSCALE
# -----------------------------------------------------------------------------
# WHY GRAYSCALE?
#   SIFT works on intensity GRADIENTS (how fast brightness changes).
#   Color is not needed and one channel instead of three = faster.
#   cv.IMREAD_GRAYSCALE converts on load: gray = 0.299 R + 0.587 G + 0.114 B.
#
#   I = the object / template (the thing we are looking for)
#   J = the scene             (the image where we look for it)
I = cv.imread("obj.jpg", cv.IMREAD_GRAYSCALE)
J = cv.imread("sce.jpg", cv.IMREAD_GRAYSCALE)

# cv.imread does NOT raise an error when the file is missing: it returns None.
# So we check it ourselves to get a clear message.
if I is None or J is None:
    raise FileNotFoundError("obj.jpg / sce.jpg not found next to TAI_TP6.py")

print("Object I size :", I.shape)    # (rows, cols) = (height, width)
print("Scene  J size :", J.shape)

# We also keep color versions, only to draw nicer results at the end.
I_color = cv.imread("obj.jpg")
J_color = cv.imread("sce.jpg")


# -----------------------------------------------------------------------------
# 2) CREATE THE SIFT OBJECT
# -----------------------------------------------------------------------------
# SIFT = Scale-Invariant Feature Transform (David Lowe, 1999 / 2004).
# It is BOTH:
#   - a DETECTOR   : finds "interesting" points (keypoints) that can be found
#                    again in another image of the same object;
#   - a DESCRIPTOR : builds a 128-number vector that describes the
#                    neighbourhood of each keypoint.
#
# HOW THE DETECTOR WORKS (concept):
#   a) Scale space : the image is blurred with Gaussians of increasing sigma
#      and downsampled in "octaves" (image / 2, / 4, ...). This simulates
#      looking at the image from far away -> gives SCALE INVARIANCE.
#   b) DoG (Difference of Gaussians) : subtract two consecutive blurred images.
#      DoG is a fast approximation of the Laplacian of Gaussian (LoG), which
#      reacts strongly to "blobs" (spots, corners) of a given size.
#   c) Extrema : a pixel is a candidate if it is bigger (or smaller) than its
#      26 neighbours : 8 in the same DoG image + 9 above + 9 below in scale.
#   d) Refinement : sub-pixel position by Taylor expansion; points with weak
#      contrast are removed (contrastThreshold), and points lying on EDGES are
#      removed (edgeThreshold, using the Hessian ratio, like Harris) because a
#      point on an edge slides along it and is not well localized.
#   e) Orientation : a histogram of gradient directions (36 bins) is computed
#      around the point; its peak gives the keypoint ORIENTATION.
#      Everything after is computed relative to it -> ROTATION INVARIANCE.
#
# Default parameters are good here:
#   nfeatures=0 (keep all), nOctaveLayers=3, contrastThreshold=0.04,
#   edgeThreshold=10, sigma=1.6
sift = cv.SIFT_create()
# (old OpenCV < 4.4 : cv.xfeatures2d.SIFT_create(), the patent expired in 2020)


# -----------------------------------------------------------------------------
# 3) DETECT THE SIFT KEYPOINTS IN I AND J   ->  sift.detect(img_gray, None)
# -----------------------------------------------------------------------------
# The 2nd argument is a MASK (None = search in the whole image).
# Result : a list of cv.KeyPoint objects. Each KeyPoint contains:
#     kp.pt       -> (x, y) position
#     kp.size     -> diameter of the meaningful neighbourhood (its SCALE)
#     kp.angle    -> dominant orientation in degrees
#     kp.response -> strength of the point
#     kp.octave   -> octave where it was found
kp_I = sift.detect(I, None)
kp_J = sift.detect(J, None)

print("\nNumber of keypoints in I (object):", len(kp_I))
print("Number of keypoints in J (scene) :", len(kp_J))

# Example: look at one keypoint to understand its content
k = kp_I[0]
print(f"Example keypoint : pos={k.pt}, size={k.size:.2f}, angle={k.angle:.1f}")


# -----------------------------------------------------------------------------
# 4) DRAW THE KEYPOINTS   ->  cv.drawKeypoints(gray, kp, img)
# -----------------------------------------------------------------------------
# - Simple version (as in the TP sheet): a small circle at each position.
img_kp_I = cv.drawKeypoints(I, kp_I, None)
img_kp_J = cv.drawKeypoints(J, kp_J, None)

# - Rich version: DRAW_RICH_KEYPOINTS draws a circle whose RADIUS = the scale
#   of the point and a line showing its ORIENTATION. This shows visually
#   that SIFT points have a position + a size + an angle.
img_rich_I = cv.drawKeypoints(I, kp_I, None,
                              flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
img_rich_J = cv.drawKeypoints(J, kp_J, None,
                              flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

# OpenCV stores colors as BGR, matplotlib expects RGB -> we convert to display.
def rgb(img):
    return cv.cvtColor(img, cv.COLOR_BGR2RGB)

plt.figure("SIFT keypoints", figsize=(14, 8))
plt.subplot(2, 2, 1); plt.imshow(rgb(img_kp_I))
plt.title(f"Object I : {len(kp_I)} keypoints"); plt.axis("off")
plt.subplot(2, 2, 2); plt.imshow(rgb(img_kp_J))
plt.title(f"Scene J : {len(kp_J)} keypoints"); plt.axis("off")
plt.subplot(2, 2, 3); plt.imshow(rgb(img_rich_I))
plt.title("Object I (rich : scale + orientation)"); plt.axis("off")
plt.subplot(2, 2, 4); plt.imshow(rgb(img_rich_J))
plt.title("Scene J (rich : scale + orientation)"); plt.axis("off")
plt.tight_layout()
# Observation : the keypoints concentrate on textured areas (the pipe, the
# letters of "Ceci n'est pas une pipe", the frame, the woman's sweater)
# and almost none appear on uniform areas (wall, beige background) because
# there is no gradient there.


# -----------------------------------------------------------------------------
# 5) COMPUTE THE SIFT DESCRIPTORS   ->  sift.compute(img, kp)
# -----------------------------------------------------------------------------
# HOW THE DESCRIPTOR IS BUILT (concept):
#   - Take a 16x16 window around the keypoint, scaled to its size and ROTATED
#     to its orientation (so it is scale and rotation invariant).
#   - Split it into 4x4 = 16 cells.
#   - In each cell, compute a histogram of gradient orientations with 8 bins
#     (weighted by gradient magnitude and a Gaussian).
#   - 16 cells x 8 bins = 128 values  ->  the 128-D descriptor.
#   - The vector is normalized (+ values clipped at 0.2 and renormalized)
#     -> invariant to LIGHTING changes (contrast / brightness).
#
# sift.compute returns (keypoints, descriptors). descriptors is a numpy
# array of shape (N, 128), type float32: one row per keypoint.
kp_I, des_I = sift.compute(I, kp_I)
kp_J, des_J = sift.compute(J, kp_J)

print("\nDescriptors I shape:", des_I.shape)   # (len(kp_I), 128)
print("Descriptors J shape:", des_J.shape)   # (len(kp_J), 128)

# NB (from the TP sheet): steps 3 + 5 can be done in ONE call :
#     kp_I, des_I = sift.detectAndCompute(I, None)
#     kp_J, des_J = sift.detectAndCompute(J, None)
# It gives the same result and is faster (the scale space is built once).


# -----------------------------------------------------------------------------
# 6) MATCHING : find the object I in the scene J
# -----------------------------------------------------------------------------
# IDEA : for each descriptor of the object, look for the MOST SIMILAR
# descriptor in the scene. Similarity = small EUCLIDEAN distance (L2 norm)
# between the two 128-D vectors:
#       d(a, b) = sqrt( sum_i (a_i - b_i)^2 )
#
# BFMatcher = Brute-Force Matcher : compares each descriptor of I with ALL
# descriptors of J and keeps the closest ones. Simple and exact.
#   - cv.NORM_L2 : the right distance for SIFT/SURF (float descriptors).
#     (NORM_HAMMING is for binary descriptors like ORB / BRIEF.)
#   - crossCheck must stay False when we use knnMatch.
bf = cv.BFMatcher(cv.NORM_L2, crossCheck=False)

# knnMatch(query, train, k=2) : for EACH descriptor of I (query) we get its
# 2 nearest neighbours in J (train). Each result is a cv.DMatch with:
#     m.queryIdx -> index of the keypoint in I
#     m.trainIdx -> index of the keypoint in J
#     m.distance -> L2 distance between the two descriptors
matches = bf.knnMatch(des_I, des_J, k=2)
print("\nRaw matches (one pair per keypoint of I):", len(matches))

# LOWE'S RATIO TEST (very important concept)
# ------------------------------------------
# The nearest neighbour is not always a correct match: every point of I gets
# a "best" match even if the object is absent! To keep only RELIABLE matches,
# we compare the best distance m with the second best n:
#     - if m.distance  << n.distance : the best match is clearly better than
#       any other candidate -> distinctive -> probably CORRECT.
#     - if m.distance ~= n.distance  : two places in J look equally similar
#       -> ambiguous (repeated texture, noise) -> probably WRONG -> reject.
# Lowe showed that the threshold 0.75 (0.7 - 0.8) removes ~90% of false
# matches while losing less than 5% of correct ones.
ratio = 0.75
good = []
for pair in matches:
    if len(pair) < 2:            # safety : sometimes fewer than 2 neighbours
        continue
    m, n = pair
    if m.distance < ratio * n.distance:
        good.append([m])         # drawMatchesKnn expects a list of lists

print(f"Good matches after ratio test ({ratio}) :", len(good))


# -----------------------------------------------------------------------------
# 7) DRAW THE MATCHES   ->  cv.drawMatchesKnn
# -----------------------------------------------------------------------------
# drawMatchesKnn puts I and J side by side and draws a line between each
# pair of matched keypoints.
# flags=NOT_DRAW_SINGLE_POINTS : do not draw keypoints without a match
# (otherwise the image is full of circles and hard to read).
img_matches = cv.drawMatchesKnn(
    I_color, kp_I, J_color, kp_J, good, None,
    matchColor=(0, 255, 0),       # green lines (BGR)
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

# For comparison : the matches WITHOUT the ratio test (best neighbour only).
# We see many crossing lines going everywhere = false matches.
all_best = [[pair[0]] for pair in matches]
img_all = cv.drawMatchesKnn(
    I_color, kp_I, J_color, kp_J, all_best, None,
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)


# -----------------------------------------------------------------------------
# 8) DISPLAY THE RESULTS
# -----------------------------------------------------------------------------
plt.figure("SIFT matching", figsize=(14, 10))
plt.subplot(2, 1, 1); plt.imshow(rgb(img_all))
plt.title(f"Without ratio test : {len(all_best)} matches (many false)")
plt.axis("off")
plt.subplot(2, 1, 2); plt.imshow(rgb(img_matches))
plt.title(f"With Lowe's ratio test ({ratio}) : {len(good)} good matches")
plt.axis("off")
plt.tight_layout()
# Observation : after the ratio test, most green lines go from the object
# to the painting on the wall (the pipe and the text "Ceci n'est pas une
# pipe") : the object has been found in the scene, despite the change of
# scale, viewpoint and lighting.

plt.show()









import os
import cv2 as cv
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))

I_color = cv.imread("obj.jpg")
J_color = cv.imread("sce.jpg")
if I_color is None or J_color is None:
    raise FileNotFoundError("obj.jpg / sce.jpg not found next to TAI_TP6.py")

I = cv.cvtColor(I_color, cv.COLOR_BGR2GRAY)
J = cv.cvtColor(J_color, cv.COLOR_BGR2GRAY)

sift = cv.SIFT_create()
kp_I, des_I = sift.detectAndCompute(I, None)
kp_J, des_J = sift.detectAndCompute(J, None)

print(f"Object I: {I.shape}, {len(kp_I)} keypoints, descriptors {des_I.shape}")
print(f"Scene  J: {J.shape}, {len(kp_J)} keypoints, descriptors {des_J.shape}")

bf = cv.BFMatcher(cv.NORM_L2)
matches = bf.knnMatch(des_I, des_J, k=2)

ratio = 0.75
all_best = [[p[0]] for p in matches if p]
good = [[p[0]] for p in matches if len(p) == 2 and p[0].distance < ratio * p[1].distance]

print(f"Matches: {len(all_best)} raw, {len(good)} after ratio test ({ratio})")

def show_grid(title, rows, cols, figsize, panels):
    fig, axes = plt.subplots(rows, cols, figsize=figsize, num=title)
    for ax, (img, subtitle) in zip(axes.flat, panels):
        ax.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        ax.set_title(subtitle)
        ax.axis("off")
    fig.tight_layout()

rich = cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
no_single = cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS

show_grid("SIFT keypoints", 2, 2, (14, 8), [
    (cv.drawKeypoints(I, kp_I, None), f"Object I : {len(kp_I)} keypoints"),
    (cv.drawKeypoints(J, kp_J, None), f"Scene J : {len(kp_J)} keypoints"),
    (cv.drawKeypoints(I, kp_I, None, flags=rich), "Object I (rich)"),
    (cv.drawKeypoints(J, kp_J, None, flags=rich), "Scene J (rich)"),
])

show_grid("SIFT matching", 2, 1, (14, 10), [
    (
        cv.drawMatchesKnn(I_color, kp_I, J_color, kp_J, all_best, None, flags=no_single),
        f"Without ratio test : {len(all_best)} matches",
    ),
    (
        cv.drawMatchesKnn(I_color, kp_I, J_color, kp_J, good, None, matchColor=(0, 255, 0), flags=no_single),
        f"With Lowe's ratio test ({ratio}) : {len(good)} good matches",
    ),
])

plt.show()
