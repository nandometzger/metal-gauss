"""The viewer's camera maths and render scheduling, checked without a browser.

viser is an optional dependency and a GPU is not always there, so everything
that decides WHAT to render is kept in pure functions and tested here: how a
viser pose becomes a view matrix, how its vertical FOV becomes intrinsics, how
big a frame is, and what the render thread does next as the camera moves,
settles and refines. The one MPS test pins the viewer's pixels to
metal-gauss-render's for the same camera, so the two tools cannot drift apart.
"""

from __future__ import annotations

import math
import sys

import pytest
import torch

from types import SimpleNamespace

import numpy as np

from metal_gauss.dataset import LazyViews
from metal_gauss.render_path import _GL2CV, intrinsics, look_at, render_frames, world_to_camera
from metal_gauss.viewer import (
    CropBox,
    Look,
    PreviewBudget,
    RenderScheduler,
    SnapState,
    TrainClock,
    depth_image,
    depth_range,
    frame_size,
    view_frame_size,
    import_viser,
    infer_up,
    intrinsics_vfov,
    letterbox,
    matrix_to_quat,
    pose_matches,
    pose_to_viewmat,
    quat_to_matrix,
    scale_K,
    sh_degree_for,
    turbo,
    vertical_fov,
    vfov_from_K,
    frustums_at_eyes,
)

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")

S = math.sqrt(0.5)


# ---------------------------------------------------------------- camera maths

def test_identity_quaternion_is_the_identity_rotation():
    assert torch.allclose(quat_to_matrix((1.0, 0.0, 0.0, 0.0)), torch.eye(3), atol=1e-7)


def test_quarter_turn_about_y():
    """wxyz order: viser's, and the one a swapped xyzw reading gets wrong."""
    R = quat_to_matrix((S, 0.0, S, 0.0))
    assert torch.allclose(R, torch.tensor([[0.0, 0.0, 1.0],
                                           [0.0, 1.0, 0.0],
                                           [-1.0, 0.0, 0.0]]), atol=1e-6)


def test_a_viser_pose_puts_its_forward_axis_on_camera_z():
    """viser poses are camera-to-world in OpenCV axes: +Z forward, +Y down.

    Turned a quarter about Y, the camera looks along world +X, so a point two
    units that way sits on the optical axis and a point below it (world +Y) is
    at positive camera-y.
    """
    position = torch.tensor([0.5, -1.0, 2.0])
    vm = pose_to_viewmat((S, 0.0, S, 0.0), position)

    def cam(p):
        return (vm @ torch.cat([p, torch.ones(1)]))[:3]

    assert torch.allclose(cam(position), torch.zeros(3), atol=1e-6)
    assert torch.allclose(cam(position + torch.tensor([2.0, 0.0, 0.0])),
                          torch.tensor([0.0, 0.0, 2.0]), atol=1e-6)
    assert torch.allclose(cam(position + torch.tensor([0.0, 1.0, 0.0])),
                          torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)


def test_an_opengl_file_is_flipped_after_the_pose():
    """The camera moves in the flipped world the framing used; the flip is last."""
    q, p = (S, 0.0, S, 0.0), torch.tensor([0.5, -1.0, 2.0])
    assert torch.equal(pose_to_viewmat(q, p, world_flip=_GL2CV), pose_to_viewmat(q, p) @ _GL2CV)


def test_intrinsics_come_from_the_vertical_fov():
    """viser reports a vertical FOV; a 90 degree one over 100 rows is f = 50."""
    K = intrinsics_vfov(200, 100, math.radians(90.0))
    assert torch.allclose(K, torch.tensor([[50.0, 0.0, 100.0],
                                           [0.0, 50.0, 50.0],
                                           [0.0, 0.0, 1.0]]), atol=1e-5)


def test_vertical_fov_matches_the_renders_horizontal_one():
    """--fov is horizontal like metal-gauss-render's; the pixels must agree."""
    W, H = 320, 160
    vfov = vertical_fov(60.0, W / H)
    assert torch.allclose(intrinsics_vfov(W, H, vfov), intrinsics(W, H, 60.0), atol=1e-4)
    assert vertical_fov(90.0, 1.0) == pytest.approx(math.radians(90.0))


@pytest.mark.parametrize("aspect, max_side, scale, want", [
    (16 / 9, 1024, 1.0, (1024, 576)),
    (0.5, 1024, 1.0, (512, 1024)),
    (16 / 9, 1024, 0.25, (256, 144)),
    (2.0, 1000, 1.0, (992, 496)),
    (10.0, 64, 0.25, (16, 16)),
])
def test_frame_size_follows_the_aspect_in_multiples_of_16(aspect, max_side, scale, want):
    """Few distinct sizes, so the MPS allocator reuses buffers instead of churning."""
    assert frame_size(aspect, max_side, scale) == want


@pytest.mark.parametrize("W0, H0, max_side, scale", [
    (800, 800, 1024, 1.0), (1000, 667, 1024, 1.0), (1000, 667, 1024, 0.25),
    (667, 1000, 512, 0.5), (1600, 900, 1024, 0.75),
])
def test_a_snapped_view_keeps_its_own_aspect_to_half_a_pixel(W0, H0, max_side, scale):
    """Rounding the short side to 16 too stretched a 1000x667 view by up to 3%.

    The long side still snaps to 16; the short side follows the photograph, so
    the scaled intrinsics stay square-pixelled to within rounding.
    """
    W, H = view_frame_size(W0, H0, max_side, scale)
    assert max(W, H) % 16 == 0 and max(W, H) <= max_side
    short, short0 = min(W, H), min(W0, H0)
    assert abs(short - max(W, H) * short0 / max(W0, H0)) <= 0.5


# ---------------------------------------------------------------- scheduling

def lens_ranges(s, now, samples):
    """Drain every lens job at `now`, completing each instantly."""
    out = []
    while (job := s.next_job(now, samples)) is not None:
        assert job.lens is not None
        out.append(job.lens)
        s.done(job, 0.01)
    return out


def test_a_new_client_gets_one_full_frame_and_then_nothing():
    """Idle means idle: no GPU work until something changes."""
    s = RenderScheduler()
    job = s.next_job(0.0, samples=0)
    assert (job.scale, job.lens, job.quality) == (1.0, None, 90)
    s.done(job, 0.02)
    assert s.next_job(0.5, samples=0) is None
    assert s.wait_s(0.5) is None


def test_moving_renders_previews_then_one_full_frame_once_settled():
    s = RenderScheduler()
    s.done(s.next_job(0.0, 0), 0.02)

    s.touch(1.0)
    preview = s.next_job(1.01, 0)
    assert preview.lens is None and preview.quality == 60
    s.done(preview, 0.01)
    assert s.next_job(1.02, 0) is None, "nothing moved since the last preview"
    assert s.wait_s(1.02) == pytest.approx(0.13)

    s.touch(1.05)
    s.done(s.next_job(1.06, 0), 0.01)
    assert s.next_job(1.15, 0) is None, "still inside the settle window"
    full = s.next_job(1.21, 0)
    assert (full.scale, full.lens, full.quality) == (1.0, None, 90)
    s.done(full, 0.02)
    assert s.next_job(2.0, 0) is None


def test_depth_of_field_refines_at_8_16_32_64_then_all_samples():
    """Once settled, no sharp pinhole frame first: bokeh would pop in over it."""
    s = RenderScheduler()
    assert lens_ranges(s, 0.0, 96) == [(0, 8), (8, 16), (16, 32), (32, 64), (64, 96)]
    assert s.next_job(1.0, 96) is None


def test_a_small_sample_count_stops_at_its_own_total():
    assert lens_ranges(RenderScheduler(), 0.0, 20) == [(0, 8), (8, 16), (16, 20)]


def test_a_change_mid_refinement_starts_the_lens_over():
    s = RenderScheduler()
    for _ in range(2):
        s.done(s.next_job(0.0, 96), 0.01)
    s.touch(1.0)
    assert s.next_job(1.01, 96).lens is None, "moving previews are pinhole"
    assert lens_ranges(s, 1.2, 96)[0] == (0, 8)


def test_a_frame_for_an_old_camera_does_not_advance_the_new_one():
    """The render thread can finish a job after the camera has already moved on."""
    s = RenderScheduler()
    stale = s.next_job(0.0, 96)
    s.touch(0.001)
    s.done(stale, 0.01)
    assert lens_ranges(s, 0.2, 96)[0] == (0, 8)


def test_preview_scale_steps_down_for_slow_frames_and_back_up():
    """Pixels cost time, so a frame at scale s costs full * s^2; hold ~30 fps."""
    s = RenderScheduler()
    s.touch(0.0)
    first = s.next_job(0.0, 0)
    assert first.scale == 1.0
    s.done(first, 0.1)                       # a full frame costs 100 ms
    s.touch(0.01)
    slow = s.next_job(0.01, 0)
    assert slow.scale == 0.5                 # 0.5^2 * 100 ms = 25 ms, 0.75^2 is 56
    s.done(slow, 0.005)                      # now 20 ms per full frame
    s.touch(0.02)
    assert s.next_job(0.02, 0).scale == 1.0


def test_a_failed_frame_waits_for_the_next_change():
    """An error must not become a hot retry loop hammering the GPU."""
    s = RenderScheduler()
    s.failed(s.next_job(0.0, 96))
    assert s.next_job(1.0, 96) is None
    assert s.wait_s(1.0) is None
    s.touch(2.0)
    assert s.next_job(2.0, 96) is not None


def test_a_changed_model_gets_a_new_full_frame_not_a_preview():
    """Training moves the splats under a still camera; that is not camera motion."""
    s = RenderScheduler()
    s.done(s.next_job(0.0, 0), 0.02)
    assert s.next_job(1.0, 0) is None
    s.invalidate()
    job = s.next_job(1.0, 0)
    assert (job.scale, job.lens, job.preview) == (1.0, None, False)


def test_a_frame_of_the_old_model_does_not_satisfy_the_new_one():
    s = RenderScheduler()
    job = s.next_job(0.0, 0)
    s.invalidate()
    s.done(job, 0.02)
    assert s.next_job(0.1, 0) is not None


def test_a_changed_model_does_not_retry_a_failed_render():
    """Every training step changes the model; a broken render must stay stopped."""
    s = RenderScheduler()
    s.failed(s.next_job(0.0, 0))
    s.invalidate()
    assert s.next_job(1.0, 0) is None


# ---------------------------------------------------------------- budget

def test_the_budget_refuses_once_its_share_is_spent_and_recovers():
    """10% of a 1 s window is 100 ms of preview; older frames age out."""
    b = PreviewBudget(0.1, window_s=1.0)
    assert b.allow(0.0)
    b.spend(0.5, 0.05)
    assert b.allow(0.5)
    b.spend(0.6, 0.05)
    assert not b.allow(0.6)
    assert not b.allow(1.5), "the frame at 0.5 s is still inside the window"
    assert b.allow(1.55)


def test_a_zero_budget_never_renders():
    assert not PreviewBudget(0.0).allow(0.0)


def test_the_budget_follows_its_slider():
    b = PreviewBudget(0.1, window_s=1.0)
    b.spend(0.0, 0.1)
    assert not b.allow(0.1)
    b.fraction = 0.5
    assert b.allow(0.1)


# ---------------------------------------------------------------- training

def test_paused_time_is_not_training_time():
    """Wall-clock, ms/step and the stall detector must not count a pause."""
    t = [0.0]
    clock = TrainClock(lambda: t[0])
    t[0] = 10.0
    assert clock.elapsed() == 10.0
    clock.pause()
    t[0] = 25.0
    assert clock.elapsed() == 10.0
    clock.pause()                            # a second pause changes nothing
    t[0] = 30.0
    clock.resume()
    assert clock.paused_s == 20.0
    t[0] = 31.0
    assert clock.elapsed() == 11.0
    clock.resume()                           # nor does a second resume
    assert clock.paused_s == 20.0


def test_a_z_up_rig_infers_z_up():
    """Blender cameras ring the object looking down at it; their ups lean inward
    and the horizontal parts cancel."""
    views = []
    for k in range(8):
        a = 2.0 * math.pi * k / 8
        eye = torch.tensor([3.0 * math.cos(a), 3.0 * math.sin(a), 1.5])
        views.append(world_to_camera(look_at(eye, torch.zeros(3), up="+z"), eye))
    assert torch.allclose(infer_up(views), torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)


def test_up_is_the_normalised_mean_of_the_camera_ups():
    front_z_up = torch.tensor([0.0, -2.0, 0.0])
    front_y_up = torch.tensor([0.0, 0.0, -2.0])
    views = [world_to_camera(look_at(front_z_up, torch.zeros(3), up="+z"), front_z_up),
             world_to_camera(look_at(front_y_up, torch.zeros(3), up="+y"), front_y_up)]
    assert torch.allclose(infer_up(views), torch.tensor([0.0, S, S]), atol=1e-6)


def _fake_live(monkeypatch, cls_name="LiveView"):
    """A LiveView with no server behind it: one client, instant fake frames."""
    import threading
    from types import SimpleNamespace as NS

    from metal_gauss import viewer as V

    live = getattr(V, cls_name).__new__(getattr(V, cls_name))
    live.clients_lock = threading.Lock()
    live._rr = 0
    live.preview_s = 0.0
    live.samples, live.aperture = NS(value=96), NS(value=0.0)
    live.status, live.readout = NS(content=""), NS(content="")
    live.source = lambda: [0] * 10
    live.wake = threading.Event()
    live.background, live.far, live.flip = (1.0, 1.0, 1.0), 100.0, None
    live._export = None
    live.path_cancel = None                  # no Path folder behind this one
    live.crop = None
    live._crop_fit_wanted, live._crop_save_wanted, live._crop_kept = False, None, None
    live.crop_count = NS(content="")
    client = V._Client(NS(scene=NS(set_background_image=lambda image, **kw: None)))
    client.pose = V._Pose((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0, 1.0)
    live.clients = {1: client}
    monkeypatch.setattr(V.torch.mps, "synchronize", lambda: None)
    monkeypatch.setattr(live, "_frame", lambda *a: (16, 16, None))
    return live, client


def test_only_frames_taken_from_running_training_count_as_preview_time(monkeypatch):
    """Paused and after-training renders cost the trainer nothing.

    Counting them put 'preview 23% of wall-clock' on screen against a 10% budget:
    the numerator had paused renders in it, the wall-clock did not.
    """
    live, client = _fake_live(monkeypatch)
    assert live.pump() == 1                  # paused / finished: no budget
    assert live.preview_s == 0.0
    client.scheduler.invalidate()
    assert live.pump(max_jobs=1, budget=PreviewBudget(1.0)) == 1
    assert live.preview_s > 0.0


def test_the_sync_a_frame_forces_is_charged_to_the_budget(monkeypatch):
    """Measured: frames alone were 9% of wall-clock, training 17% slower.

    The flush before a frame stalls the trainer's CPU/GPU pipelining, so the
    budget pays for it. The adaptive preview scale still sees render time only.
    """
    import time as _time

    from metal_gauss import viewer as V

    live, client = _fake_live(monkeypatch)
    monkeypatch.setattr(V.torch.mps, "synchronize", lambda: _time.sleep(0.03))
    render_times = []
    real_done = client.scheduler.done
    monkeypatch.setattr(client.scheduler, "done",
                        lambda job, s: (render_times.append(s), real_done(job, s)))
    budget = PreviewBudget(1.0)
    assert live.pump(max_jobs=1, budget=budget) == 1
    assert live.preview_s >= 0.03
    assert sum(s for _, s in budget._frames) >= 0.03
    assert render_times and render_times[0] < 0.03


def test_reading_the_loss_is_charged_to_the_budget(monkeypatch):
    """loss.item() synchronises too; it happens only because a browser watches."""
    import time as _time
    from types import SimpleNamespace as NS

    live, _ = _fake_live(monkeypatch, "TrainingView")
    live.budget = PreviewBudget(1.0)
    live._stats, live.stats = {}, NS(content="")
    live._loss_at = live._stats_at = -math.inf
    monkeypatch.setattr(live, "invalidate_all", lambda: None)
    monkeypatch.setattr(live, "pump", lambda **kw: 0)
    slow_loss = NS(item=lambda: (_time.sleep(0.03), 0.5)[1])
    live.after_step(10, 5, slow_loss, TrainClock())
    assert live._stats["loss"] == 0.5
    assert live.preview_s >= 0.03
    assert sum(s for _, s in live.budget._frames) >= 0.03


def test_finishing_releases_a_pause_that_arrived_too_late(monkeypatch):
    """Pause clicked after the last step must not leave a live 'Resume' button."""
    from types import SimpleNamespace as NS

    live, _ = _fake_live(monkeypatch, "TrainingView")
    live.paused = True
    live.pause_button = NS(label="Resume", disabled=False)
    live._stats, live.stats = {}, NS(content="")
    monkeypatch.setattr(live, "invalidate_all", lambda: None)
    monkeypatch.setattr(live, "serve_forever", lambda: None)
    live.finish()
    assert live.paused is False
    assert (live.pause_button.label, live.pause_button.disabled) == ("Pause", True)
# ---------------------------------------------------------------- cameras

@pytest.mark.parametrize("wxyz, R", [
    ((1.0, 0.0, 0.0, 0.0), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ((S, S, 0.0, 0.0), [[1, 0, 0], [0, 0, -1], [0, 1, 0]]),        # quarter turn about x
    ((S, 0.0, S, 0.0), [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),        # about y
    ((S, 0.0, 0.0, S), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),        # about z
    ((0.0, 1.0, 0.0, 0.0), [[1, 0, 0], [0, -1, 0], [0, 0, -1]]),   # half turn: w = 0
    ((0.5, 0.5, 0.5, 0.5), [[0, 0, 1], [1, 0, 0], [0, 1, 0]]),     # 120 deg about (1,1,1)
])
def test_matrix_to_quat_recovers_known_rotations(wxyz, R):
    """wxyz order, w >= 0. Frustums are placed with this, so a sign slip
    points every camera the wrong way."""
    got = matrix_to_quat(torch.tensor(R, dtype=torch.float32))
    assert got == pytest.approx(wxyz, abs=1e-6)


def test_matrix_to_quat_round_trips_arbitrary_rotations():
    g = torch.Generator().manual_seed(7)
    for _ in range(50):
        q = torch.nn.functional.normalize(torch.randn(4, generator=g), dim=0)
        R = quat_to_matrix(tuple(q.tolist()))
        assert torch.allclose(quat_to_matrix(matrix_to_quat(R)), R, atol=1e-5)


def test_vertical_fov_from_intrinsics():
    K = torch.tensor([[70.0, 0.0, 64.0], [0.0, 50.0, 50.0], [0.0, 0.0, 1.0]])
    assert vfov_from_K(K, 100) == pytest.approx(math.pi / 2)


def test_scale_K_follows_each_axis_separately():
    """Principal point included: a frame shrunk unevenly moves its centre."""
    K = torch.tensor([[100.0, 0.0, 64.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]])
    assert torch.allclose(scale_K(K, (128, 96), (64, 24)),
                          torch.tensor([[50.0, 0.0, 32.0], [0.0, 27.5, 12.0], [0.0, 0.0, 1.0]]))


def test_letterbox_pads_rows_when_the_frame_is_wider_than_the_window():
    image = np.full((4, 8, 3), 200, dtype=np.uint8)
    out = letterbox(image, 1.0, (10, 20, 30))
    assert out.shape == (8, 8, 3)
    assert (out[2:6] == 200).all()
    assert (out[:2] == [10, 20, 30]).all() and (out[6:] == [10, 20, 30]).all()


def test_letterbox_pads_columns_when_the_frame_is_narrower_than_the_window():
    image = np.full((8, 4, 3), 200, dtype=np.uint8)
    out = letterbox(image, 1.0, (10, 20, 30))
    assert out.shape == (8, 8, 3)
    assert (out[:, 2:6] == 200).all()
    assert (out[:, :2] == [10, 20, 30]).all() and (out[:, 6:] == [10, 20, 30]).all()


def test_letterbox_leaves_a_matching_frame_alone():
    image = np.full((4, 8, 3), 200, dtype=np.uint8)
    assert letterbox(image, 2.0, (0, 0, 0)).shape == (4, 8, 3)
    assert letterbox(image, 8 / 4.2, (0, 0, 0)).shape == (4, 8, 3), "within a pixel"


def _pose(wxyz, position):
    return SimpleNamespace(wxyz=tuple(wxyz), position=tuple(position))


def test_a_pose_matches_its_camera_but_not_a_moved_or_turned_one():
    q = (S, 0.0, S, 0.0)
    assert pose_matches(_pose(q, (1.0, 2.0, 3.0)), q, (1.0, 2.0, 3.0), tol=1e-3)
    assert not pose_matches(_pose(q, (1.0, 2.0, 3.002)), q, (1.0, 2.0, 3.0), tol=1e-3)
    one_degree = math.radians(1.0)
    turned = (math.cos(0.5 * (math.pi / 2 + one_degree)), 0.0,
              math.sin(0.5 * (math.pi / 2 + one_degree)), 0.0)
    assert not pose_matches(_pose(turned, (1.0, 2.0, 3.0)), q, (1.0, 2.0, 3.0), tol=1e-3)


def test_a_pose_matches_whatever_roll_the_browser_chose():
    """viser rebuilds a camera from position, look_at and its own up direction,
    so a rolled training camera comes back unrolled. Only where it is and where
    it looks decide whether the browser arrived."""
    roll = math.radians(30.0)
    rolled = torch.tensor(quat_to_matrix((S, 0.0, S, 0.0)).tolist()) @ torch.tensor(
        [[math.cos(roll), -math.sin(roll), 0.0], [math.sin(roll), math.cos(roll), 0.0],
         [0.0, 0.0, 1.0]])
    assert pose_matches(_pose(matrix_to_quat(rolled), (0.0, 0.0, 0.0)),
                        (S, 0.0, S, 0.0), (0.0, 0.0, 0.0), tol=1e-3)


def test_a_snap_survives_the_poses_on_the_way_in():
    """The browser may report in-between poses before it reaches the camera."""
    snap = SnapState()
    assert [snap.update(m) for m in (False, False, True, True)] == [True, True, True, True]
    assert snap.update(False) is False


def test_a_snap_ends_when_the_camera_leaves():
    snap = SnapState()
    assert snap.update(True) is True
    assert snap.update(False) is False


def test_the_frustum_a_browser_eye_sits_on_is_the_one_to_hide():
    """A frustum whose apex is the eye catches every click, at distance zero.

    Found in the browser: clicks on three different frustums all arrived as
    train/0, the camera the view had opened on, so nothing else could be
    snapped to. Hidden frustums are not pickable.
    """
    centres = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    assert frustums_at_eyes(centres, [], 0.2) == set()
    assert frustums_at_eyes(centres, [(0.0, 0.0, 0.0)], 0.2) == {0}
    assert frustums_at_eyes(centres, [(1.05, 0.0, 0.0), (0.0, 2.0, 0.1)], 0.2) == {1, 2}
    assert frustums_at_eyes(centres, [(0.5, 0.0, 0.0)], 0.2) == set()


def test_lazy_views_report_whether_they_have_been_decoded():
    """The viewer draws held-out cameras only once decoded; it must not decode."""
    decodes = []

    def materialise():
        decodes.append(1)
        return ["a", "b"]

    views = LazyViews(2, materialise)
    assert not views.materialised
    assert len(views) == 2 and not views.materialised and decodes == []
    assert views[1] == "b"
    assert views.materialised and decodes == [1]


def test_stats_survive_a_snap_ending_on_another_thread(monkeypatch):
    """Click and camera callbacks drop the 'view' line on viser's threads.

    Checking for the key and then reading it raced with that: the line could
    vanish between the two and raise KeyError on the training thread.
    """
    from types import SimpleNamespace as NS

    class SnapEndsMidRead(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if key == "view":
                self.pop("view", None)       # the callback thread wins the race
            return value

    live, _ = _fake_live(monkeypatch, "TrainingView")
    live.stats = NS(content="")
    live._stats = SnapEndsMidRead(step=10, active=5, ms_step=20.0, view="view r_0.png: 30 dB")
    live._show_stats()
    assert "step 10" in live.stats.content


def test_the_readout_reports_what_a_frame_cost():
    """Frame time, splats, size, and the GPU memory behind them."""
    from metal_gauss.viewer import readout_text

    assert readout_text(0.02, 600_000, 1024, 576, fps=50.0, gb=3.25) == (
        "20.0 ms/frame · 600,000 splats · 1024×576 · 50 fps · 3.2 GB")
    assert readout_text(0.3, 1_000, 512, 512, samples=96) == (
        "300.0 ms/frame · 1,000 splats · 512×512 · 96 samples")


# ---------------------------------------------------------------- video export

def test_the_export_plan_is_one_camera_per_frame():
    """Poses come from the path; intrinsics from each frame's own FOV."""
    from metal_gauss.keyframes import Keyframe
    from metal_gauss.viewer import export_plan, intrinsics_vfov, pose_to_viewmat

    keys = [Keyframe((0.0, 0.0, -3.0), (1.0, 0.0, 0.0, 0.0), 1.0),
            Keyframe((3.0, 0.0, 0.0), (S, 0.0, S, 0.0), 0.5)]
    plan = export_plan(keys, frames=4, resolution=256, aspect=2.0, loop=True)

    assert len(plan) == 4
    vm, K = plan[0]
    assert torch.equal(vm, pose_to_viewmat(keys[0].wxyz, keys[0].position))
    assert torch.equal(K, intrinsics_vfov(256, 128, keys[0].fov))
    assert not torch.equal(plan[1][1], K), "a changing FOV changes the intrinsics"


def test_an_opengl_scene_exports_with_the_flip_last():
    from metal_gauss.keyframes import Keyframe
    from metal_gauss.viewer import export_plan, pose_to_viewmat

    keys = [Keyframe((0.0, 0.0, -3.0), (1.0, 0.0, 0.0, 0.0), 1.0)]
    plan = export_plan(keys, frames=1, resolution=64, aspect=1.0, world_flip=_GL2CV)
    assert torch.equal(plan[0][0],
                       pose_to_viewmat(keys[0].wxyz, keys[0].position, world_flip=_GL2CV))


def test_an_export_frame_is_rendered_and_charged_like_a_preview(monkeypatch):
    """The video shares the trainer's preview budget, one frame per pump."""
    from types import SimpleNamespace as NS

    from metal_gauss import viewer as V

    live, client = _fake_live(monkeypatch)
    written = []
    live._export = V._Export(
        plan=[(torch.eye(4), torch.eye(3))] * 3, W=16, H=16,
        writer=NS(write=written.append, close=lambda: written.append("closed"),
                  abort=lambda: written.append("aborted")),
        out="path.mp4", radius=0.0, samples=0, focus=1.0)
    live.path_progress = NS(content="")
    monkeypatch.setattr(V, "render_view", lambda *a, **kw: torch.zeros(16, 16, 3))
    budget = PreviewBudget(1.0)

    assert live.pump(max_jobs=1, budget=budget) == 1
    assert len(written) == 1, "one frame per pump, before any client work"
    assert live.preview_s > 0.0 and sum(s for _, s in budget._frames) > 0.0
    assert "1/3" in live.path_progress.content

    live.pump(max_jobs=1, budget=budget)
    live.pump(max_jobs=1, budget=budget)
    assert written[-1] == "closed" and live._export is None


def test_a_failed_export_frame_leaves_no_half_written_video(monkeypatch):
    from types import SimpleNamespace as NS

    from metal_gauss import viewer as V

    live, _ = _fake_live(monkeypatch)
    events = []
    live._export = V._Export(
        plan=[(torch.eye(4), torch.eye(3))] * 3, W=16, H=16,
        writer=NS(write=lambda f: None, close=lambda: events.append("closed"),
                  abort=lambda: events.append("aborted")),
        out="path.mp4", radius=0.0, samples=0, focus=1.0)
    live.path_progress = NS(content="")

    def boom(*a, **kw):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(V, "render_view", boom)
    live.pump(max_jobs=1)

    assert events == ["aborted"], "no half-written mp4 left behind"
    assert live._export is None, "and no retrying it every pump"
    # In the Path panel: a preview frame succeeding right after clears the
    # shared status line, and the failure would go unread.
    assert "out of memory" in live.path_progress.content
    # The live preview carries on: a broken export is not a broken viewer.
    monkeypatch.setattr(live, "_frame", lambda *a: (16, 16, None))
    client = next(iter(live.clients.values()))
    client.scheduler.invalidate()
    assert live.pump(max_jobs=1) == 1


def test_a_stale_export_finishing_does_not_cancel_the_next_one(monkeypatch):
    """Cancel, start another, then the cancelled one's frame fails on the render thread.

    Its cleanup used to clear whatever export was current, so the new video
    stopped after one frame with the old one's error on the panel.
    """
    from types import SimpleNamespace as NS

    from metal_gauss.viewer import _Export

    live, _ = _fake_live(monkeypatch, "TrainingView")
    live.path_progress = NS(content="")
    live.path_export, live.path_cancel = NS(disabled=True), NS(disabled=False)

    def _export(out):
        return _Export(plan=[], W=16, H=16, writer=NS(abort=lambda: None), out=out,
                       radius=0.0, samples=1, focus=1.0)

    cancelled, current = _export("old.mp4"), _export("new.mp4")
    live._export = current
    live._finish_export(cancelled, "**export failed:** `BrokenPipeError`")

    assert live._export is current
    assert live.path_export.disabled and not live.path_cancel.disabled
    assert "failed" not in live.path_progress.content

    live._finish_export(current, f"wrote {current.out}")
    assert live._export is None
    assert live.path_progress.content == "wrote new.mp4"


def test_missing_viser_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "viser", None)
    with pytest.raises(SystemExit, match=r"metal-gauss\[viewer\]"):
        import_viser()


# ---------------------------------------------------------------- crop box

def test_a_crop_box_keeps_what_is_inside_it():
    """Half-open on neither side: a splat exactly on the face is kept."""
    box = CropBox(position=(1.0, 0.0, 0.0), wxyz=(1.0, 0.0, 0.0, 0.0), size=(2.0, 2.0, 2.0))
    means = torch.tensor([[1.0, 0.0, 0.0],      # centre
                          [2.0, 1.0, 1.0],      # the corner, exactly on it
                          [2.001, 0.0, 0.0],    # just past the +x face
                          [-0.5, 0.0, 0.0]])    # outside
    assert box.mask(means).tolist() == [True, True, False, False]


def test_a_rotated_crop_box_is_not_an_axis_aligned_one():
    """The point of an oriented box: junk in a tilted capture is not axis-aligned.

    A slab 2 long and 0.5 thick, turned 45 degrees about Z, keeps what lies
    along its own X and rejects what lies along the world's.
    """
    eighth = math.radians(45.0) / 2.0
    box = CropBox(position=(0.0, 0.0, 0.0), size=(2.0, 0.5, 2.0),
                  wxyz=(math.cos(eighth), 0.0, 0.0, math.sin(eighth)))
    along_its_own_x = torch.tensor([[0.7, 0.7, 0.0]])
    along_world_x = torch.tensor([[0.9, 0.0, 0.0]])
    assert box.mask(along_its_own_x).tolist() == [True]
    assert box.mask(along_world_x).tolist() == [False]

    upright = CropBox(position=(0.0, 0.0, 0.0), wxyz=(1.0, 0.0, 0.0, 0.0), size=(2.0, 0.5, 2.0))
    assert upright.mask(along_its_own_x).tolist() == [False]
    assert upright.mask(along_world_x).tolist() == [True]


def test_a_zero_size_box_keeps_nothing_and_a_huge_one_keeps_everything():
    means = torch.randn(64, 3, generator=torch.Generator().manual_seed(0))
    empty = CropBox((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    everything = CropBox((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (1e6, 1e6, 1e6))
    assert int(empty.mask(means).sum()) == 0
    assert int(everything.mask(means).sum()) == len(means)


def test_selecting_slices_every_tensor_together():
    """One mask has to crop means, quats, scales, opacities and both SH bands."""
    from metal_gauss.viewer import SplatBatch

    n = 6
    batch = SplatBatch(means=torch.arange(n * 3, dtype=torch.float32).reshape(n, 3),
                       quats=torch.zeros(n, 4), scales=torch.ones(n, 3),
                       opacities=torch.linspace(0.0, 1.0, n),
                       sh=torch.zeros(n, 1, 3), sh_rest=torch.zeros(n, 15, 3),
                       sh_degree=3, antialias=True)
    keep = torch.tensor([True, False, True, False, False, True])
    out = batch.select(keep)

    assert len(out) == 3
    assert torch.equal(out.means, batch.means[keep])
    assert torch.equal(out.opacities, batch.opacities[keep])
    assert out.sh_rest is not None and out.sh_rest.shape[0] == 3
    assert (out.sh_degree, out.antialias) == (3, True)


def test_selecting_without_higher_bands_stays_none():
    from metal_gauss.viewer import SplatBatch

    batch = SplatBatch(torch.zeros(4, 3), torch.zeros(4, 4), torch.ones(4, 3),
                       torch.ones(4), torch.zeros(4, 16, 3), None, 3)
    assert batch.select(torch.tensor([True, False, True, False])).sh_rest is None


def test_a_batch_becomes_splats_with_its_bands_joined():
    """The trainer keeps the DC band separate; a file wants one SH tensor."""
    from metal_gauss.viewer import SplatBatch

    n = 5
    dc = torch.randn(n, 1, 3, generator=torch.Generator().manual_seed(1))
    rest = torch.randn(n, 15, 3, generator=torch.Generator().manual_seed(2))
    batch = SplatBatch(torch.zeros(n, 3), torch.zeros(n, 4), torch.ones(n, 3),
                       torch.ones(n), dc, rest, 3)
    sp = batch.to_splats()

    assert sp.sh.shape == (n, 16, 3)
    assert torch.equal(sp.sh[:, :1], dc) and torch.equal(sp.sh[:, 1:], rest)
    assert sp.sh_degree == 3

    single = SplatBatch(torch.zeros(n, 3), torch.zeros(n, 4), torch.ones(n, 3),
                        torch.ones(n), torch.zeros(n, 16, 3), None, 3)
    assert single.to_splats().sh.shape == (n, 16, 3)


def test_no_crop_hands_the_batch_straight_through(monkeypatch):
    """Cropping costs a gather over every splat; an unused box must not pay it."""
    from metal_gauss.viewer import SplatBatch

    live, _ = _fake_live(monkeypatch)
    batch = SplatBatch(torch.zeros(4, 3), torch.zeros(4, 4), torch.ones(4, 3),
                       torch.ones(4), torch.zeros(4, 16, 3), None, 3)
    live.crop = None
    assert live._cropped(batch) is batch

    live.crop = CropBox((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (1e6, 1e6, 1e6))
    assert live._cropped(batch) is not batch
    assert len(live._cropped(batch)) == 4


# ---------------------------------------------------------------- render modes

# Entries of Google's 256-entry Turbo table (the one matplotlib ships as
# "turbo"), indexed 0..255. The viewer keeps every fifth; 0, 50, 100, 125, 200
# and 255 are among those, the others fall between two of them.
TURBO_256 = {
    0: (0.18995, 0.07176, 0.23217), 50: (0.24946, 0.59943, 0.99835),
    63: (0.16529, 0.72620, 0.93161), 100: (0.24797, 0.96423, 0.54303),
    125: (0.61088, 0.99514, 0.25280), 127: (0.63323, 0.99195, 0.23937),
    128: (0.64362, 0.98999, 0.23356), 191: (0.98590, 0.50479, 0.13367),
    200: (0.95801, 0.39958, 0.08831), 255: (0.47960, 0.01583, 0.01055),
}


def _hue(rgb: torch.Tensor) -> torch.Tensor:
    """HSV hue in degrees of (..., 3) colours."""
    r, g, b = rgb.unbind(-1)
    mx, mn = rgb.max(dim=-1).values, rgb.min(dim=-1).values
    d = (mx - mn).clamp_min(1e-12)
    h = torch.where(mx == r, ((g - b) / d) % 6.0,
                    torch.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0))
    return 60.0 * h


def test_turbo_is_googles_table():
    """Exact at the entries kept, within one 8-bit level between them."""
    for i, want in TURBO_256.items():
        got = turbo(torch.tensor(i / 255.0))
        tol = 1e-5 if i % 5 == 0 else 1.0 / 255.0
        assert torch.allclose(got, torch.tensor(want), atol=tol), i


def test_turbo_runs_from_violet_to_red_without_turning_back():
    """Turbo's hue falls monotonically, 284 degrees to under 1. A table read
    backwards, shuffled or interpolated across the wrong rows breaks that."""
    hue = _hue(turbo(torch.linspace(0.0, 1.0, 1001)))
    assert hue[0] == pytest.approx(284.2, abs=0.1) and hue[-1] == pytest.approx(0.7, abs=0.1)
    assert (hue[1:] < hue[:-1]).all()


def test_turbo_clamps_outside_its_range():
    out = turbo(torch.tensor([-3.0, 0.0, 1.0, 7.0]))
    assert torch.equal(out[0], out[1]) and torch.equal(out[2], out[3])
    assert turbo(torch.zeros(4, 5)).shape == (4, 5, 3)


def test_depth_range_is_the_frames_own_percentiles_weighted_by_coverage():
    """2nd to 98th percentile of the pixels' depth, each pixel weighted by its
    alpha: a few close floaters and a faint haze far away do not stretch it."""
    depth = torch.linspace(1.0, 2.0, 1000)
    alpha = torch.ones(1000)
    lo, hi = depth_range(depth, alpha)
    assert lo == pytest.approx(1.02, abs=2e-3) and hi == pytest.approx(1.98, abs=2e-3)

    # 10 opaque floaters at 0.1, and 500 haze pixels at 50 with alpha 0.02.
    scene = torch.cat([depth, torch.full((10,), 0.1), torch.full((500,), 50.0)])
    weights = torch.cat([alpha, torch.ones(10), torch.full((500,), 0.02)])
    lo, hi = depth_range(scene, weights)
    assert 1.0 <= lo < 1.05 and 1.95 < hi <= 2.0
    _, unweighted = depth_range(scene, torch.ones_like(scene))
    assert unweighted == 50.0, "counted as solid, the haze would take the top third"


def test_depth_range_of_an_empty_frame_is_none():
    assert depth_range(torch.full((8, 8), 3.0), torch.zeros(8, 8)) is None


def test_depth_is_the_alpha_weighted_mean_not_the_raw_sum():
    """A pixel half covered by a splat at z=4 is at depth 4, not 2: the raw sum
    would put every soft edge nearer the camera than the surface it belongs to."""
    total = torch.tensor([[0.5 * 4.0, 1.0 * 4.0, 1.0 * 1.0, 1.0 * 7.0]])
    alpha = torch.tensor([[0.5, 1.0, 1.0, 1.0]])
    bg = (0.0, 0.0, 0.0)
    out = depth_image(total, alpha, bg)
    assert torch.allclose(out[0, 0], 0.5 * out[0, 1], atol=1e-6)


def test_depth_colours_run_near_blue_to_far_red_across_the_frame():
    """Monotonic in depth: the hue falls left to right along a depth ramp."""
    depth = torch.linspace(2.0, 6.0, 64).repeat(4, 1)
    alpha = torch.ones_like(depth)
    hue = _hue(depth_image(depth * alpha, alpha, (1.0, 1.0, 1.0))[0])
    assert (hue[1:] <= hue[:-1]).all() and hue[0] > 200.0 and hue[-1] < 20.0


def test_a_constant_depth_frame_is_one_colour_not_nan():
    """A wall facing the camera has no range to divide by."""
    alpha = torch.ones(8, 8)
    out = depth_image(3.0 * alpha, alpha, (1.0, 1.0, 1.0))
    assert torch.isfinite(out).all()
    assert torch.allclose(out, turbo(torch.tensor(0.5)).expand(8, 8, 3), atol=1e-6)


def test_an_empty_frame_is_all_background():
    out = depth_image(torch.zeros(4, 6), torch.zeros(4, 6), (1.0, 0.5, 0.0))
    assert torch.equal(out, torch.tensor([1.0, 0.5, 0.0]).expand(4, 6, 3))


def test_uncovered_pixels_show_the_background_and_soft_ones_blend_into_it():
    """No threshold: a pixel's coverage blends its depth colour over the
    background, the way the colour render blends its splats."""
    total = torch.tensor([[0.0, 0.25 * 2.0, 1.0 * 2.0, 1.0 * 5.0]])
    alpha = torch.tensor([[0.0, 0.25, 1.0, 1.0]])
    out = depth_image(total, alpha, (1.0, 1.0, 1.0))
    assert torch.equal(out[0, 0], torch.ones(3))
    assert torch.allclose(out[0, 1], 0.25 * out[0, 2] + 0.75, atol=1e-6)


def test_a_dominant_flat_layer_does_not_hide_what_is_in_front_of_it():
    """98% of a frame on one wall puts both its 2nd and 98th percentile on the
    wall. The minimum span keeps the range around the wall, so a small object
    in front (1%) takes the near end, one behind (1%) the far end, and the wall
    the middle: three colours, not one."""
    depth = torch.full((100, 100), 3.0)
    depth[0, :] = 1.0
    depth[1, :] = 5.0
    alpha = torch.ones_like(depth)
    out = depth_image(depth * alpha, alpha, (1.0, 1.0, 1.0))
    assert torch.allclose(out[0, 0], turbo(torch.tensor(0.0)), atol=1e-6)
    assert torch.allclose(out[1, 0], turbo(torch.tensor(1.0)), atol=1e-6)
    assert torch.allclose(out[50, 50], turbo(torch.tensor(0.5)), atol=1e-6)


def test_faint_outliers_do_not_flatten_a_shallow_object():
    """An object 20 away with 0.5 of relief, as a zoomed-out model or a facade
    across the street is, plus faint haze far behind and faint floaters near
    the camera. The range stays on the object: the outliers carry almost no
    alpha, and the unweighted nearest-to-farthest range (0.5 to 100) would
    leave the object half a percent of the map."""
    relief = torch.linspace(20.0, 20.5, 9480)
    haze, floaters = torch.full((300,), 100.0), torch.full((20,), 0.5)
    depth = torch.cat([relief, haze, floaters])
    alpha = torch.cat([torch.ones(9480), torch.full((300,), 0.01), torch.full((20,), 0.01)])
    lo, hi = depth_range(depth, alpha)
    assert 19.5 < lo < 20.0 and 20.5 < hi < 21.0
    assert 0.5 / (hi - lo) > 0.4, "the object spans a good part of the map"
    out = depth_image(depth * alpha, alpha, (1.0, 1.0, 1.0))
    assert float((out[0] - out[9479]).abs().max()) > 0.3, "near and far relief differ"


def test_a_flat_wall_does_not_stretch_its_jitter_over_the_map():
    """A wall's own splat jitter is not structure. The range is at least 5% of
    the median depth wide, so 0.1% of jitter stays near the middle colour
    instead of running from one end of the map to the other."""
    g = torch.Generator().manual_seed(0)
    depth = 3.0 + 0.003 * (torch.rand(64, 64, generator=g) * 2.0 - 1.0)
    alpha = torch.ones_like(depth)
    lo, hi = depth_range(depth, alpha)
    assert hi - lo == pytest.approx(0.05 * 3.0, rel=1e-3)
    assert lo < float(depth.min()) and hi > float(depth.max())
    out = depth_image(depth, alpha, (1.0, 1.0, 1.0))
    assert float((out - turbo(torch.tensor(0.5))).abs().max()) < 0.08


def test_the_sh_slider_clamps_to_the_files_degree():
    """The slider runs 0..the file's degree; the trainer's model is degree 3
    while it is still warming up its bands, so the render clamps as well."""
    assert sh_degree_for(None, 3) == 3, "default: the file's own"
    assert [sh_degree_for(d, 3) for d in (0, 1, 2, 3)] == [0, 1, 2, 3]
    assert sh_degree_for(3, 1) == 1
    assert sh_degree_for(-1, 3) == 0


def _two_clients(monkeypatch):
    from types import SimpleNamespace as NS

    from metal_gauss import viewer as V

    live, a = _fake_live(monkeypatch)
    b = V._Client(NS(scene=NS(set_background_image=lambda image, **kw: None)))
    b.pose = a.pose
    live.clients[2] = b
    seen = []
    monkeypatch.setattr(live, "_frame", lambda client, job, pose, samples, batch, look:
                        (seen.append((client, look)), (16, 16, None))[1])
    return live, a, b, seen


def test_render_mode_is_per_client(monkeypatch):
    """Like the snap: one browser on depth leaves the other on colour."""
    live, a, b, seen = _two_clients(monkeypatch)
    live.set_look(a, Look("depth", 3))
    live.pump()
    assert {id(c): look for c, look in seen} == {id(a): Look("depth", 3), id(b): Look()}


def test_a_mode_change_redraws_only_that_client(monkeypatch):
    """Nothing about scheduling changes: a new look is a touch, as a moved
    camera is, and the other browser's frame is still current."""
    import time

    live, a, b, seen = _two_clients(monkeypatch)
    assert live.pump() == 2
    assert live.pump() == 0, "both settled"

    live.set_look(b, Look("alpha"))
    t = time.monotonic() + 1.0
    job = b.scheduler.next_job(t, 0)
    assert job is not None and not job.preview
    assert a.scheduler.next_job(t, 0) is None
    b.scheduler.done(job, 0.01)

    live.set_look(b, Look("alpha"))          # the same look again is no change
    assert b.scheduler.next_job(t + 1.0, 0) is None


def _lens_live(monkeypatch):
    """A LiveView whose real _frame refines a 32x32 lens frame."""
    from types import SimpleNamespace as NS

    from metal_gauss import viewer as V

    live, client = _fake_live(monkeypatch)
    monkeypatch.undo()                       # the real _frame
    live.max_resolution, live.auto_focus = NS(value=32), NS(value=True)
    live.aperture, live.focus = NS(value=0.05), NS(value=1.0)
    return live, client, V


def test_a_defocused_depth_frame_averages_depth_before_colouring_it(monkeypatch):
    """Lens samples are averaged as depth and coverage, then coloured once.

    Averaging coloured frames would mix two percentile ranges: here one sample
    has the left half near and the other has it far, so their mean depth is
    flat and the frame one colour, where averaged colours would be a blend of
    both ends of the map.
    """
    live, client, V = _lens_live(monkeypatch)

    def planes(depth_left, depth_right):
        d = torch.cat([torch.full((32, 16), depth_left), torch.full((32, 16), depth_right)], 1)
        return torch.stack([d, torch.ones(32, 32)], dim=-1)

    samples = iter([planes(1.0, 2.0), planes(3.0, 2.0)])
    monkeypatch.setattr(V, "render_planes", lambda *a, **kw: next(samples))
    W, H, image = live._frame(client, V.Job(1.0, (0, 2), False, 0), client.pose, 2,
                              None, Look("depth"))
    flat = (turbo(torch.tensor(0.5)) * 255.0).round().to(torch.uint8)
    assert (W, H) == (32, 32)
    assert (torch.from_numpy(image) == flat).all()


def test_a_defocused_alpha_frame_is_the_mean_coverage(monkeypatch):
    live, client, V = _lens_live(monkeypatch)
    samples = iter([torch.zeros(32, 32, 1), torch.ones(32, 32, 1)])
    monkeypatch.setattr(V, "render_planes", lambda *a, **kw: next(samples))
    _, _, image = live._frame(client, V.Job(1.0, (0, 2), False, 0), client.pose, 2,
                              None, Look("alpha"))
    assert (image == 128).all()


def test_alpha_is_grey_whatever_the_background():
    """A measurement, not a picture: the background does not enter it."""
    from metal_gauss.viewer import planes_to_image

    planes = torch.tensor([[[0.0], [0.25], [1.0]]])
    for bg in ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (0.2, 0.4, 0.6)):
        assert torch.equal(planes_to_image(planes, "alpha", bg), planes.expand(1, 3, 3))


def _snapped(monkeypatch):
    """A TrainingView whose one client is snapped to a 64x48 camera, drawn into
    a square window; render_planes records the look and returns `fill` planes."""
    from types import SimpleNamespace as NS

    from metal_gauss import viewer as V

    live, client = _fake_live(monkeypatch, "TrainingView")
    monkeypatch.undo()                       # the real _frame
    live.max_resolution, live.show_photo = NS(value=64), NS(value=False)
    live._fill = (255, 255, 255)
    view = NS(image=torch.zeros(48, 64, 3, dtype=torch.uint8), viewmat=torch.eye(4),
              K=intrinsics(64, 48, 50.0), name="r_0")
    client.snap = V._Snap("train", 0, view, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    looks = []

    def planes(batch, vm, K, W, H, background, far, look):
        looks.append(look)
        if look.mode == "alpha":
            return torch.ones(H, W, 1)
        return torch.stack([torch.full((H, W), 2.0), torch.ones(H, W)], dim=-1)

    monkeypatch.setattr(V, "render_planes", planes)

    def frame(look):
        return live._frame(client, V.Job(1.0, None, True, 0), client.pose, 0, None, look)
    return frame, looks


def test_a_snapped_camera_shows_the_clients_mode_too(monkeypatch):
    """The trainer's snapped view draws its own camera; the mode still applies."""
    frame, looks = _snapped(monkeypatch)
    W, H, image = frame(Look("depth"))
    assert looks == [Look("depth")]
    assert (W, H) == (64, 64), "the 64x48 view letterboxed into a square window"
    flat = (turbo(torch.tensor(0.5)) * 255.0).round().to(torch.uint8)
    assert (torch.from_numpy(image[32]) == flat).all()
    assert (image[0] == 255).all()


def test_alpha_mode_letterboxes_with_black(monkeypatch):
    """Bars in the white background would read as full coverage around the view."""
    frame, _ = _snapped(monkeypatch)
    _, _, image = frame(Look("alpha"))
    assert (image[32] == 255).all(), "the view, fully covered"
    assert (image[0] == 0).all() and (image[-1] == 0).all(), "the bars, nothing"


class _FakeFolder:
    open = False

    def __enter__(self):
        self.open = True

    def __exit__(self, *exc):
        self.open = False


class _FakeControl:
    def __init__(self, folder, **kw):
        self.kw = kw
        self.value = kw.get("initial_value")
        self.disabled = kw.get("disabled", False)
        self.in_folder = folder.open
        self._callbacks = []

    def on_update(self, cb):
        self._callbacks.append(cb)
        return cb

    def set(self, value):
        """What a browser does: a new value, then the update callbacks."""
        self.value = value
        for cb in self._callbacks:
            cb(None)


class _FakeGui:
    """Records the controls created through it, as viser's GUI api would add them."""

    def __init__(self, folder):
        self.folder, self.controls = folder, {}

    def add_dropdown(self, label, options, **kw):
        self.controls[label] = _FakeControl(self.folder, options=tuple(options), **kw)
        return self.controls[label]

    def add_slider(self, label, **kw):
        self.controls[label] = _FakeControl(self.folder, **kw)
        return self.controls[label]


def _look_controls(monkeypatch, degree):
    from types import SimpleNamespace as NS

    live, a, b, _ = _two_clients(monkeypatch)
    folder = _FakeFolder()
    live.render_folder, live.max_resolution, live.sh_degree = folder, NS(order=10.0), degree
    live.server = NS(gui=_FakeGui(folder))
    for client in (a, b):
        client.handle.gui = _FakeGui(folder)
        live._add_look_controls(client)
    return live, a, b


def test_each_browser_gets_its_own_mode_and_sh_controls(monkeypatch):
    """Through the browser's own GUI, inside the Render folder, above Max
    resolution: viser copies a server-wide control's value to every tab."""
    live, a, b = _look_controls(monkeypatch, 1)
    assert live.server.gui.controls == {}
    mode, sh = a.handle.gui.controls["Mode"], a.handle.gui.controls["SH degree"]
    assert mode.in_folder and sh.in_folder
    assert mode.kw["order"] < sh.kw["order"] < live.max_resolution.order
    assert mode.kw["options"] == ("colour", "depth", "alpha") and mode.value == "colour"
    assert (sh.kw["min"], sh.kw["max"], sh.kw["step"], sh.value) == (0, 1, 1, 1)
    assert not sh.disabled

    sh.set(0)
    assert (a.look, b.look) == (Look("colour", 0), Look())
    mode.set("depth")
    assert (a.look, b.look) == (Look("depth", 0), Look())
    assert sh.disabled, "SH changes nothing in depth or alpha"
    mode.set("colour")
    assert not sh.disabled
    assert not b.handle.gui.controls["SH degree"].disabled


def test_a_degree_0_file_gets_no_sh_slider(monkeypatch):
    """Nothing to choose between, so nothing to show."""
    _, a, _ = _look_controls(monkeypatch, 0)
    assert set(a.handle.gui.controls) == {"Mode"}
    a.handle.gui.controls["Mode"].set("alpha")
    assert a.look == Look("alpha")


def test_the_slider_stops_at_the_degree_of_the_file_opened(monkeypatch):
    """main() hands the file's degree to the viewer; nothing assumes 3."""
    from metal_gauss import viewer as V
    from metal_gauss.io import Splats

    made = {}

    class Recorder:
        def __init__(self, viser, source, **kw):
            made.update(kw)

        def serve_forever(self):
            pass

    g = torch.Generator().manual_seed(0)
    n = 64
    sp = Splats(torch.randn(n, 3, generator=g),
                torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1),
                torch.rand(n, 3, generator=g) * 0.1, torch.rand(n, generator=g),
                torch.zeros(n, 4, 3), 1)
    monkeypatch.setattr(V, "import_viser", lambda: None)
    monkeypatch.setattr(V.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(V, "load_splats", lambda path, device: sp)
    monkeypatch.setattr(V, "LiveView", Recorder)
    assert V.main(["scene.ply"]) == 0
    assert made["sh_degree"] == 1


# ---------------------------------------------------------------- pixels

def _tiny_scene(seed: int, n: int, device: str):
    from metal_gauss.io import Splats

    g = torch.Generator().manual_seed(seed)
    means = torch.randn(n, 3, generator=g) * 0.4 + torch.tensor([0.0, 0.0, 3.0])
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1)
    return Splats(means, quats, torch.rand(n, 3, generator=g) * 0.05 + 0.01,
                  torch.rand(n, generator=g) * 0.8 + 0.1,
                  torch.randn(n, 16, 3, generator=g) * 0.3, 3).to(device)


@mps
def test_the_depth_composite_matches_the_torch_reference():
    """Splat colour replaced by camera-space z, composited by the Metal
    kernel, against the float64 torch rasteriser with z computed here."""
    from metal_gauss import torch_ref
    from metal_gauss.render_path import camera_path
    from metal_gauss.viewer import SplatBatch, depth_planes

    sp = _tiny_scene(5, 300, "mps")
    W, H = 64, 48
    vm = camera_path(torch.zeros(3), torch.tensor([0.0, 0.0, 3.0]), 8, 10.0, "orbit")[3]
    K = intrinsics(W, H, 50.0)
    ours = depth_planes(SplatBatch.from_splats(sp), vm, K, W, H, far=100.0).cpu()

    cpu = sp.to("cpu")
    means = cpu.means.double()
    z = (means @ vm[:3, :3].double().T + vm[:3, 3].double())[:, 2]
    total, alpha, _ = torch_ref.render(
        means, cpu.quats.double(), cpu.scales.double(), cpu.opacities.double(), None,
        K.double(), vm.double(), W, H, colors=z[:, None].expand(-1, 3), background=None)

    assert float(alpha.max()) > 0.9 and float((alpha > 0.5).float().mean()) > 0.1
    # Measured: alpha within 1.5e-6, the sum within 4e-6, the mean within 4e-7.
    assert torch.allclose(ours[..., 1].double(), alpha, atol=1e-4)
    assert torch.allclose(ours[..., 0].double(), total[..., 0], atol=1e-4 * float(z.max()))
    solid = alpha > 0.5
    mean_ours = ours[..., 0].double()[solid] / ours[..., 1].double()[solid]
    mean_ref = total[..., 0][solid] / alpha[solid]
    assert torch.allclose(mean_ours, mean_ref, rtol=1e-4)


@mps
def test_a_layer_of_splats_at_one_depth_reads_that_depth_everywhere():
    """Whatever the coverage, a pixel made only of splats at z = 2.5 is at 2.5."""
    from metal_gauss.io import Splats
    from metal_gauss.viewer import SplatBatch, depth_planes

    g = torch.Generator().manual_seed(9)
    n = 400
    means = torch.cat([torch.rand(n, 2, generator=g) * 3.2 - 1.6, torch.full((n, 1), 2.5)], 1)
    flat = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(n, 4).contiguous()
    scales = torch.cat([torch.rand(n, 2, generator=g) * 0.05 + 0.02, torch.full((n, 1), 1e-4)], 1)
    sp = Splats(means, flat, scales, torch.rand(n, generator=g) * 0.9 + 0.05,
                torch.zeros(n, 16, 3), 3).to("mps")
    W = H = 64
    out = depth_planes(SplatBatch.from_splats(sp), torch.eye(4), intrinsics(W, H, 60.0),
                       W, H, far=100.0).cpu()
    covered = out[..., 1] > 1e-3
    assert float(covered.float().mean()) > 0.5
    assert torch.allclose(out[..., 0][covered] / out[..., 1][covered],
                          torch.tensor(2.5), rtol=1e-5)


@mps
def test_colour_mode_is_the_plain_render_and_alpha_mode_its_alpha():
    """The default look changes nothing; the SH slider is render()'s own
    sh_degree; alpha is the alpha render() returns next to the colour."""
    from metal_gauss.api import render
    from metal_gauss.render_path import camera_path
    from metal_gauss.viewer import SplatBatch, render_planes, render_view

    sp = _tiny_scene(2, 2000, "mps")
    batch = SplatBatch.from_splats(sp)
    W = H = 64
    vm = camera_path(torch.zeros(3), torch.tensor([0.0, 0.0, 3.0]), 8, 10.0, "orbit")[1]
    K = intrinsics(W, H, 50.0)
    bg = (1.0, 1.0, 1.0)

    assert torch.equal(render_planes(batch, vm, K, W, H, bg, 100.0, Look()),
                       render_view(batch, vm, K, W, H, bg, 100.0))
    rgb0, alpha, _ = render(sp.means, sp.quats, sp.scales, sp.opacities, sp.sh, K, vm, W, H,
                            sh_degree=0, backend="metal", background=bg)
    _, alpha3, _ = render(sp.means, sp.quats, sp.scales, sp.opacities, sp.sh, K, vm, W, H,
                          sh_degree=3, backend="metal", background=bg)
    assert torch.equal(alpha, alpha3), "coverage does not depend on the SH degree"
    dc = render_planes(batch, vm, K, W, H, bg, 100.0, Look("colour", 0))
    assert torch.equal(dc, rgb0.clamp(0.0, 1.0))
    assert not torch.equal(dc, render_view(batch, vm, K, W, H, bg, 100.0))
    assert torch.equal(render_planes(batch, vm, K, W, H, bg, 100.0, Look("alpha", 3)),
                       alpha[..., None])


@mps
def test_the_viewer_renders_exactly_what_metal_gauss_render_does():
    from metal_gauss.io import Splats
    from metal_gauss.render_path import camera_path
    from metal_gauss.viewer import SplatBatch, render_view

    g = torch.Generator().manual_seed(0)
    n = 4000
    means = torch.randn(n, 3, generator=g) * 0.4 + torch.tensor([0.0, 0.0, 3.0])
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1)
    sp = Splats(means, quats, torch.rand(n, 3, generator=g) * 0.05 + 0.01,
                torch.rand(n, generator=g) * 0.8 + 0.1,
                torch.randn(n, 16, 3, generator=g) * 0.3, 3).to("mps")
    W = H = 96
    vm = camera_path(torch.zeros(3), torch.tensor([0.0, 0.0, 3.0]), 8, 10.0, "orbit")[2]
    K = intrinsics(W, H, 50.0)

    ours = render_view(SplatBatch.from_splats(sp), vm, K, W, H,
                       background=(1.0, 1.0, 1.0), far=100.0)
    theirs = next(iter(render_frames(sp, [vm], K, W, H, background=(1.0, 1.0, 1.0))))
    assert torch.equal(ours, theirs)


@mps
def test_a_cropped_batch_draws_the_splats_the_box_keeps():
    """Cropping is a selection, not a second renderer: the pixels must match
    what rendering only the kept splats gives."""
    from metal_gauss.io import Splats
    from metal_gauss.render_path import camera_path
    from metal_gauss.viewer import SplatBatch, render_view

    g = torch.Generator().manual_seed(3)
    n = 3000
    means = torch.randn(n, 3, generator=g) * 0.5 + torch.tensor([0.0, 0.0, 3.0])
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1)
    sp = Splats(means, quats, torch.rand(n, 3, generator=g) * 0.05 + 0.01,
                torch.rand(n, generator=g) * 0.8 + 0.1,
                torch.randn(n, 16, 3, generator=g) * 0.3, 3).to("mps")
    box = CropBox((0.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0), (0.6, 0.6, 0.6))
    keep = box.mask(sp.means)
    assert 0 < int(keep.sum()) < n, "the box has to actually cut something"

    W = H = 96
    vm = camera_path(torch.zeros(3), torch.tensor([0.0, 0.0, 3.0]), 8, 10.0, "orbit")[2]
    K = intrinsics(W, H, 50.0)
    cropped = render_view(SplatBatch.from_splats(sp).select(keep), vm, K, W, H,
                          background=(1.0, 1.0, 1.0), far=100.0)
    kept_only = render_view(SplatBatch.from_splats(sp.subset(keep)), vm, K, W, H,
                            background=(1.0, 1.0, 1.0), far=100.0)
    assert torch.equal(cropped, kept_only)
