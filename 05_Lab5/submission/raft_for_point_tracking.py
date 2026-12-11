import os

import numpy as np
import torch
from tqdm import tqdm

from raft_core.raftnet import Raftnet
from visualizer_mp4 import Visualizer

# The CoTracker3 code version used to compute the reference score of 92.94%.
COTRACKER_REPO = "facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d"


def get_device() -> torch.device:
    """Uses a GPU if one is available (CUDA or Apple Silicon), else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CoTracker3Online(torch.nn.Module):
    def __init__(self, model_name="cotracker3_online", grid_size=10):
        super().__init__()
        self.grid_size = grid_size
        self.cotracker = torch.hub.load(COTRACKER_REPO, model_name, trust_repo=True, skip_validation=True)
        self.cotracker.eval()

    def forward(self, rgbs, query_points):
        T, _, H, W = rgbs.shape
        N, _ = query_points.shape

        assert rgbs.shape == (T, 3, H, W)
        assert rgbs.dtype == torch.uint8
        assert query_points.shape == (N, 3)

        # Forward pass: https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/predictor.py#L230
        self.cotracker(
            video_chunk=rgbs[None].float(),
            queries=query_points[None].float(),
            grid_size=self.grid_size,
            is_first_step=True,
        )
        for t in tqdm(range(0, T - self.cotracker.step, self.cotracker.step), desc="Running CoTracker3 Online..."):
            pred_tracks, pred_visibility = self.cotracker(video_chunk=rgbs[None, t: t + self.cotracker.step * 2])
        pred_tracks = pred_tracks.squeeze(0)
        pred_visibility = pred_visibility.squeeze(0)

        assert pred_tracks.shape == (T, N, 2)
        assert pred_visibility.shape == (T, N)

        return pred_tracks, pred_visibility


def compute_tracking_accuracy(
        pred_tracks: torch.Tensor,
        gt_tracks: torch.Tensor,
        gt_vis: torch.Tensor,
        query_points: torch.Tensor,
        distance_threshold_px: float,
) -> float:
    T, N, _ = gt_tracks.shape
    assert gt_tracks.shape == (T, N, 2)
    assert gt_vis.shape == (T, N)
    assert pred_tracks.shape == (T, N, 2)
    assert query_points.shape == (N, 3)
    # TODO: Compute distance-within-threshold accuracy. (10pts)
    #  - For each track n, only evaluate timesteps t > query_points[n, 0] and where gt_vis is True.
    #  - Count positions where the Euclidean error <= distance_threshold_px.
    #  - Compute accuracy per track, then average over tracks.

    track_accuracies = []
    for n in range(N):
        query_frame = int(query_points[n, 0])
        first_frame = query_frame + 1
        # seleccct the starting frame and all later frames for track n and read visibility flags
        visible = gt_vis[first_frame:, n].bool()

        predicted = pred_tracks[first_frame:, n][visible]
        actual = gt_tracks[first_frame:, n][visible]

        distances = torch.linalg.vector_norm(predicted - actual, dim=1)

        correct_count = (distances <= distance_threshold_px).sum().item()
        track_accuracy = correct_count / len(distances)
        track_accuracies.append(track_accuracy)

    within_threshold_acc = sum(track_accuracies) / len(track_accuracies)

    assert 0.0 <= within_threshold_acc <= 1.0

    return within_threshold_acc


class RaftPointTracker:
    """
    Implements a point tracker that uses the RAFT algorithm for optical flow estimation
    from https://arxiv.org/abs/2003.12039. The tracker computes the forward flow between
    each pair of consecutive frames and chains these flows to estimate the trajectories of the
    query points.
    """

    def __init__(self, checkpoint_path):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        if self.checkpoint_path is not None and not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Raft checkpoint not found at {self.checkpoint_path}")
        print(f"Loading Raft model from {self.checkpoint_path}")
        self.device = get_device()
        self.model = Raftnet(ckpt_name=self.checkpoint_path)
        self.model = self.model.to(self.device).eval()

    def forward(self, rgbs, query_points):
        # T... number of frames
        T, _, H, W = rgbs.shape
        # N..numer of points
        N = query_points.shape[0]

        assert rgbs.shape == (T, 3, H, W)
        assert rgbs.dtype == torch.uint8
        assert query_points.shape == (N, 3) # each row is (start_frame, x, y).

        # TODO: Implement point tracking using RAFT optical flow. (40pts total)
        #  - Compute forward optical flow between consecutive frames using RAFT. (10/40pts)
        #  - For each point, starting from its query position, use the forward flows to
        #    track its position through the video frames. (30/40pts)
        #  - Return the estimated trajectories of all points over all frames. Positions before a
        #    point's query frame are not evaluated, so any value is fine there.

        # extract the starting frame of each point as an integer index
        start_frames = query_points[:, 0].to(device=self.device, dtype=torch.long)
        point_ids = torch.arange(N, device=self.device)

        # one (x, y) position for each frame and point
        trajectories = torch.zeros(T, N, 2, device=self.device, dtype=torch.float32)
        # store each point's starting (x,y)
        trajectories[start_frames, point_ids] = query_points[:, 1:3].to(
            device=self.device, dtype=trajectories.dtype
        )
        for t in range(T-1):
            # Compute forward optical flow between consecutive frames using RAFT.
            # Estimate motion between the two frames
            frame_pair = rgbs[t:t + 2].to(device=self.device, dtype=torch.float32)
            flow, _ = self.model(frame_pair[:1], frame_pair[1:])

            # Select points whose starting frame has arrived
            active = start_frames <= t
            # Read (x, y) positions in frame t
            xy = trajectories[t, active]
            # First split the columns into x&y, then find the nearest pixel for each point -> convert to integer pixel indices
            x, y = xy.round().long().unbind(dim=1)
            # keep the indices within the image indices
            x = x.clamp(0, W - 1)
            y = y.clamp(0, H - 1)

            # Look up motion of (x, y) positions in frame t
            displacement = flow[0, :, y, x].T
            # write positions in frame t+1
            trajectories[t + 1, active] = xy + displacement

        assert trajectories.shape == (T, N, 2)

        return trajectories.to(rgbs.device), None


def main(
        datapoint_npz_path="data/horsejump-high.npz",
        logs_dir="results/tracking",
        distance_threshold_px=10.0,
):
    os.makedirs(logs_dir, exist_ok=True)

    # Load datapoint
    data = np.load(datapoint_npz_path, allow_pickle=True)
    rgbs = torch.from_numpy(data["video"]).permute(0, 3, 1, 2)
    gt_tracks = torch.from_numpy(data["traj"])
    gt_vis = torch.from_numpy(data["vis"])
    query_points = torch.from_numpy(data["query_points"])

    T, C, H, W = rgbs.shape
    N = gt_tracks.shape[1]
    assert rgbs.shape == (T, 3, H, W)
    assert gt_tracks.shape == (T, N, 2)
    assert gt_vis.shape == (T, N)
    assert query_points.shape == (N, 3)
    print(f"Loaded sequence {datapoint_npz_path} with {T} frames, {N} points, resolution {W}x{H}.")

    # Unpack query points and make sure they match GT tracks at queried timestep
    query_points_t = query_points[:, 0].long()
    query_points_xy = query_points[:, 1:3]
    assert torch.allclose(gt_tracks[query_points_t, torch.arange(N)], query_points_xy)

    # Visualize GT tracks
    visualizer = Visualizer(save_dir=logs_dir, pad_value=0, fps=30, show_first_frame=0, tracks_leave_trace=-1)
    viz_gt, _ = visualizer.visualize(
        video=rgbs[None],
        tracks=gt_tracks[None],
        visibility=gt_vis[None],
        query_frame=query_points_t[None],
        filename="ground_truth",
        title="Ground Truth",
    )

    # Run CoTracker3 (~2 min on CPU)
    tracker = CoTracker3Online()
    with torch.no_grad():
        cotracker_pred_tracks, cotracker_pred_vis = tracker.forward(rgbs, query_points)
    cotracker_acc = compute_tracking_accuracy(
        pred_tracks=cotracker_pred_tracks,
        gt_tracks=gt_tracks,
        gt_vis=gt_vis,
        query_points=query_points,
        distance_threshold_px=distance_threshold_px,
    )
    viz_cotracker, _ = visualizer.visualize(
        video=rgbs[None],
        tracks=cotracker_pred_tracks[None],
        visibility=cotracker_pred_vis[None],
        query_frame=query_points_t[None],
        filename="cotracker",
        title=f"CoTracker3 (acc @ {distance_threshold_px}px: {cotracker_acc * 100:.2f}%)",
    )
    print(f"CoTracker3 Online accuracy @ {distance_threshold_px}px: {cotracker_acc * 100:.2f}%")
    # should print 92.94%

    # Run RAFT (~10 min on a laptop CPU, ~2 min on an Apple Silicon or CUDA GPU)
    raft_tracker = RaftPointTracker(checkpoint_path="checkpoints/raft-things.pth")
    with torch.no_grad():
        raft_pred_tracks, _ = raft_tracker.forward(rgbs, query_points)
    raft_acc = compute_tracking_accuracy(
        pred_tracks=raft_pred_tracks,
        gt_tracks=gt_tracks,
        gt_vis=gt_vis,
        query_points=query_points,
        distance_threshold_px=distance_threshold_px,
    )
    viz_raft, _ = visualizer.visualize(
        video=rgbs[None],
        tracks=raft_pred_tracks[None],
        visibility=None,
        query_frame=query_points_t[None],
        filename="raft",
        title=f"RAFT (acc @ {distance_threshold_px}px: {raft_acc * 100:.2f}%)",
    )
    print(f"RAFT accuracy @ {distance_threshold_px}px: {raft_acc * 100:.2f}%")
    # should print about 60.8% (bilinear flow lookup) or about 59.2% (nearest-pixel flow lookup)

    # Create additional visualization
    rows = []
    rows.append([viz_gt, viz_cotracker, viz_raft])
    for track_idx in [0, 5, 15]:
        row = []
        for title_prefix, filename, tracks, visib in [
            ("Ground Truth", "ground_truth", gt_tracks, gt_vis),
            ("CoTracker3", "cotracker", cotracker_pred_tracks, cotracker_pred_vis),
            ("RAFT", "raft", raft_pred_tracks, None),
        ]:
            acc = compute_tracking_accuracy(
                pred_tracks=tracks[:, track_idx:track_idx + 1],
                gt_tracks=gt_tracks[:, track_idx:track_idx + 1],
                gt_vis=gt_vis[:, track_idx:track_idx + 1],
                query_points=query_points[track_idx:track_idx + 1],
                distance_threshold_px=distance_threshold_px,
            )
            viz, _ = visualizer.visualize(
                video=rgbs[None],
                tracks=tracks[None, :, track_idx:track_idx + 1],
                visibility=None if visib is None else visib[None, :, track_idx:track_idx + 1],
                query_frame=query_points_t[track_idx:track_idx + 1][None],
                filename=f"track{track_idx}_{filename}",
                title=f"{title_prefix} - Track {track_idx} (acc @ {distance_threshold_px}px: {acc * 100:.2f}%)",
                save_video=False,
            )
            row.append(viz)
        rows.append(row)
    viz_final = torch.cat([torch.cat(r, dim=-1) for r in rows], dim=-2)
    visualizer.save_video(viz_final, visualizer.save_dir, "comparison", fps=visualizer.fps)
    print("Done. Visualizations saved to:", logs_dir)


if __name__ == "__main__":
    main()
