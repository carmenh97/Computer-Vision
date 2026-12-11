import numpy as np

from impl.dlt import BuildProjectionConstraintMatrix
from impl.util import MakeHomogeneous, HNormalize
from impl.sfm.corrs import GetPairMatches
# from impl.opt import ImageResiduals, OptimizeProjectionMatrix

# # Debug
# import matplotlib.pyplot as plt
# from impl.vis import Plot3DPoints, PlotCamera, PlotProjectedPoints


def EstimateEssentialMatrix(K, im1, im2, matches):
  # Normalize coordinates (to points on the normalized image plane)
  # Extract Keypoints
  # K shape: (3, 3)
  # im1 shape: (2048, 3072, 3)
  # im2 shape: (2048, 3072, 3)
  # macthes sape: (5765, 2)
  # extract keypoints, shape: (5762, 2) -> [[x1, y1], [x2, y2],...]
  x1 = im1.kps[matches[:, 0]]
  x2 = im2.kps[matches[:, 1]]
  # homogeneous coordinates -> shape: (5762, 3)
  x1 = np.column_stack((x1, np.ones(x1.shape[0])))
  x2 = np.column_stack((x2, np.ones(x2.shape[0])))
  # lift the keypoints to the normalized image plane -> shape: (5762, 3)
  # they are currently pixel coordinates -> these coordinates depend on the cameras intrinsic parameters (focal length, prinicpal point)

  normalized_kps1 = (np.linalg.inv(K)@x1.T).T
  normalized_kps2 = (np.linalg.inv(K)@x2.T).T

  
  # Assemble constraint matrix as equation 1
  constraint_matrix = np.zeros((matches.shape[0], 9))
  for i in range(matches.shape[0]):
    # TODO
    # Add the constraints
    # constraint coefficients in 1d
    constraint_matrix[i]= np.outer(normalized_kps1[i], normalized_kps2[i]).flatten()
  
  # Solve for the nullspace of the constraint matrix
  _, _, vh = np.linalg.svd(constraint_matrix)
  vectorized_E_hat = vh[-1,:]

  # TODO
  # Reshape the vectorized matrix to it's proper shape again
  E_hat = vectorized_E_hat.reshape(3, 3)

  # TODO
  # We need to fulfill the internal constraints of E
  # The first two singular values need to be equal, the third one zero.
  # Since E is up to scale, we can choose the two equal singluar values arbitrarily
  U, S, Vh = np.linalg.svd(E_hat)
  # overwrite diagonal of matrix with two equal singular values (1) and the third with (0)
  S_new = np.diag([1, 1, 0])
  E = U @ S_new @ Vh

  # This is just a quick test that should tell you if your estimated matrix is not correct
  # It might fail if you estimated E in the other direction (i.e. kp2' * E * kp1)
  # You can adapt it to your assumptions.
  for i in range(matches.shape[0]):
    kp1 = normalized_kps1[i,:]
    kp2 = normalized_kps2[i,:]

    assert(abs(kp1.transpose() @ E @ kp2) < 0.01)

  return E


def DecomposeEssentialMatrix(E):

  u, s, vh = np.linalg.svd(E)

  # Determine the translation up to sign
  t_hat = u[:,-1]

  W = np.array([
    [0, -1, 0],
    [1, 0, 0],
    [0, 0, 1]
  ])

  # Compute the two possible rotations
  R1 = u @ W @ vh
  R2 = u @ W.transpose() @ vh

  # Make sure the orthogonal matrices are proper rotations (Determinant should be 1)
  if np.linalg.det(R1) < 0:
    R1 *= -1

  if np.linalg.det(R2) < 0:
    R2 *= -1

  # Assemble the four possible solutions
  sols = [
    (R1, t_hat),
    (R2, t_hat),
    (R1, -t_hat),
    (R2, -t_hat)
  ]

  return sols

def TriangulatePoints(K, im1, im2, matches):

  R1, t1 = im1.Pose()
  R2, t2 = im2.Pose()
  # Projection matrices describe how a 3D point is projected into each image.
  P1 = K @ np.append(R1, np.expand_dims(t1, 1), 1)
  P2 = K @ np.append(R2, np.expand_dims(t2, 1), 1)

  # Ignore matches that already have a triangulated point
  new_matches = np.zeros((0, 2), dtype=int)

  num_matches = matches.shape[0]
  for i in range(num_matches):
    p3d_idx1 = im1.GetPoint3DIdx(matches[i, 0])
    p3d_idx2 = im2.GetPoint3DIdx(matches[i, 1])
    if p3d_idx1 == -1 and p3d_idx2 == -1:
      new_matches = np.append(new_matches, matches[[i]], 0)


  num_new_matches = new_matches.shape[0]

  points3D = np.zeros((num_new_matches, 3))

  for i in range(num_new_matches):

    kp1 = im1.kps[new_matches[i, 0], :]
    kp2 = im2.kps[new_matches[i, 1], :]

    # H & Z Sec. 12.2
    # Given x1, x2, P1, P2, estimate X
    A = np.array([
      kp1[0] * P1[2] - P1[0],
      kp1[1] * P1[2] - P1[1],
      kp2[0] * P2[2] - P2[0],
      kp2[1] * P2[2] - P2[1]
    ])

    _, _, vh = np.linalg.svd(A)
    homogeneous_point = vh[-1]
    # transform homogeneous coordinates to cartesian coordinates
    points3D[i] = homogeneous_point[:-1] / homogeneous_point[-1]


  # We need to keep track of the correspondences between image points and 3D points
  im1_corrs = new_matches[:,0]
  im2_corrs = new_matches[:,1]

  # TODO
  # Filter points behind the cameras by transforming them into each camera space and checking the depth (Z)
  # Make sure to also remove the corresponding rows in `im1_corrs` and `im2_corrs`

  # Filter points behind the first camera

  # im1_corrs do not contain 3D coordinates but keypoint indices
  # they contain indices of the 2D keypoints corresponding to each reconstrcted 3D point
  # example: im1_corrs = [12, 25, 67], im2_corrs = [35, 48, 91], points3D = [(2.0,3.0,5.0),(1.5, 2.1, 4.2), (3.2, 1.0, 6.7)]
  # therfore: points3D[0] is the reconstructed 3D point observed as keypoint 12 in image 1 and keypoint 35 in image 2.
  # transform back to camera 1 coordinate system: points_cam = R1 points_3D + t1
  points_cam = (R1@points3D.T).T + t1
  # filter points in front of first camera: Z_camera > 0 
  filter_front_cam = points_cam[:, 2] > 0
  im1_corrs = im1_corrs[filter_front_cam]
  im2_corrs = im2_corrs[filter_front_cam]
  points3D = points3D[filter_front_cam]

  # Filter points behind the second camera
  points_cam = (R2@points3D.T).T + t2
  # filter points in front of second camera: Z_camera > 0 
  filter_front_cam = points_cam[:, 2] > 0
  im1_corrs = im1_corrs[filter_front_cam]
  im2_corrs = im2_corrs[filter_front_cam]
  points3D = points3D[filter_front_cam] 

  return points3D, im1_corrs, im2_corrs

def EstimateImagePose(points2D, points3D, K):  

  # TODO
  # We use points in the normalized image plane.
  # This removes the 'K' factor from the projection matrix.
  # We don't normalize the 3D points here to keep the code simpler.
  # Points are stored in rows, so append the homogeneous coordinate as a column.
  points2D_homogeneous = MakeHomogeneous(points2D, ax=1)
  normalized_points2D = (np.linalg.inv(K)@points2D_homogeneous.T).T

  constraint_matrix = BuildProjectionConstraintMatrix(normalized_points2D, points3D)

  # We don't use optimization here since we would need to make sure to only optimize on the se(3) manifold
  # (the manifold of proper 3D poses). This is a bit too complicated right now.
  # Just DLT should give good enough results for this dataset.

  # Solve for the nullspace
  _, _, vh = np.linalg.svd(constraint_matrix)
  P_vec = vh[-1,:]
  P = np.reshape(P_vec, (3, 4), order='C')

  # Make sure we have a proper rotation
  u, s, vh = np.linalg.svd(P[:,:3])
  R = u @ vh

  if np.linalg.det(R) < 0:
    R *= -1

  _, _, vh = np.linalg.svd(P)
  C = np.copy(vh[-1,:])

  t = -R @ (C[:3] / C[3])

  return R, t

def TriangulateImage(K, image_name, images, registered_images, matches):

  # TODO 
  # Loop over all registered images and triangulate new points with the new image.
  # Make sure to keep track of all new 2D-3D correspondences, also for the registered images

  # get image whose pose has been estimated
  image = images[image_name]
  points3D = np.zeros((0,3))
  # You can save the correspondences for each image in a dict and refer to the `local` new point indices here.
  # Afterwards you just add the index offset before adding the correspondences to the images.
  corrs = {}
  used_keypoints = {}
  for curr_image_name in registered_images:
    curr_image = images[curr_image_name]
    # matches is a dict containing matches for all image pairs
    # we just want the keypoints of curr_image and image
    # get matches between curr_image and image
    pair_matches = GetPairMatches(image_name, curr_image_name, matches)
    # calculate 3D point from 2D coordinates from both cameras
    # new_points contains the reconstructed 3D points calculated from matching 2D keypoints in image and curr_image
    # kp1_ids and kp2_idxs contain correspondences that survived traingulation and filtering
    new_points, kp1_idxs, kp2_idxs = TriangulatePoints(K, image, curr_image, pair_matches)

    for point, kp1, kp2 in zip(new_points, kp1_idxs, kp2_idxs):
      # check if point was already reconstructed
      if kp1 not in used_keypoints:
        used_keypoints[kp1] = len(points3D)
        np.vstack((points3D, point))

        # store 2D-3D correspondance
        corrs.setdefault(image_name, ([], []))
        # store 2D keypoint indices
        corrs[image_name][0].append(kp1)
        # store corresponding 3D point indices
        corrs[image_name][1].append(used_keypoints[kp1])

      point_idx = used_keypoints[kp1]
      # store for the registered image which 3D point its keypoint observes
      corrs.setdefault(curr_image_name, ([], []))
      corrs[curr_image_name][0].append(kp2)
      corrs[curr_image_name][1].append(point_idx)
  return points3D, corrs
  
