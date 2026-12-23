"""CLEAR MOT and IDF1 scoring for 2D MOTChallenge box tracks."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from yolo_edge_bench.benchmark import box_iou


def mot_xywh_to_xyxy(box: list[float] | tuple[float, ...]) -> np.ndarray:
    """Convert MOTChallenge [left, top, width, height] to [x1, y1, x2, y2]."""
    left, top, width, height = (float(v) for v in box[:4])
    return np.array([left, top, left + width, top + height], dtype=np.float64)


def xyxy_to_mot_xywh(box: list[float] | tuple[float, ...] | np.ndarray) -> list[float]:
    """Convert [x1, y1, x2, y2] to MOTChallenge [left, top, width, height]."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def linear_sum_assignment_max(scores: np.ndarray) -> list[tuple[int, int]]:
    """Maximize assignment on a rectangular score matrix (Hungarian / Kuhn-Munkres)."""
    if scores.size == 0:
        return []
    n_rows, n_cols = scores.shape
    dim = max(n_rows, n_cols)
    # Square min-cost matrix; dummy cells cost 0 so unmatched rows/cols stay free.
    cost = np.zeros((dim, dim), dtype=np.float64)
    cost[:n_rows, :n_cols] = -np.asarray(scores, dtype=np.float64)
    assignment = _hungarian_min(cost)
    pairs: list[tuple[int, int]] = []
    for r, c in enumerate(assignment):
        if r < n_rows and c < n_cols:
            pairs.append((r, c))
    return pairs


def _hungarian_min(cost: np.ndarray) -> list[int]:
    """Return column index assigned to each row for a square min-cost matrix."""
    n = int(cost.shape[0])
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int32)
    way = np.zeros(n + 1, dtype=np.int32)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = float(cost[i0 - 1, j - 1]) - float(u[i0]) - float(v[j])
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = float(minv[j])
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [0] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            assignment[int(p[j]) - 1] = j - 1
    return assignment


def match_frame(
    gt_boxes: list[np.ndarray],
    hyp_boxes: list[np.ndarray],
    *,
    iou_threshold: float = 0.50,
    gt_ids: list[int] | None = None,
    hyp_ids: list[int] | None = None,
    prev_match: dict[int, int] | None = None,
) -> list[tuple[int, int]]:
    """Match GT and hypothesis boxes in one frame at the given IoU gate.

    When previous CLEAR correspondences are provided, those pairs are kept
    first if both IDs are still present and IoU remains above the gate.
    Remaining boxes are then matched by Hungarian assignment.
    """
    if not gt_boxes or not hyp_boxes:
        return []
    scores = np.zeros((len(gt_boxes), len(hyp_boxes)), dtype=np.float64)
    for i, gt in enumerate(gt_boxes):
        for j, hyp in enumerate(hyp_boxes):
            scores[i, j] = box_iou(gt, hyp)

    matched: list[tuple[int, int]] = []
    used_gt: set[int] = set()
    used_hyp: set[int] = set()
    if prev_match and gt_ids is not None and hyp_ids is not None:
        hyp_index = {hid: j for j, hid in enumerate(hyp_ids)}
        for i, gid in enumerate(gt_ids):
            prev_hid = prev_match.get(int(gid))
            if prev_hid is None:
                continue
            j = hyp_index.get(int(prev_hid))
            if j is None or i in used_gt or j in used_hyp:
                continue
            if scores[i, j] >= iou_threshold:
                matched.append((i, j))
                used_gt.add(i)
                used_hyp.add(j)

    remain_gt = [i for i in range(len(gt_boxes)) if i not in used_gt]
    remain_hyp = [j for j in range(len(hyp_boxes)) if j not in used_hyp]
    if remain_gt and remain_hyp:
        sub = scores[np.ix_(remain_gt, remain_hyp)]
        for ri, rj in linear_sum_assignment_max(sub):
            gi = remain_gt[ri]
            hj = remain_hyp[rj]
            if scores[gi, hj] >= iou_threshold:
                matched.append((gi, hj))
    return matched


def score_mot_sequence(
    gt_frames: dict[int, list[dict[str, Any]]],
    hyp_frames: dict[int, list[dict[str, Any]]],
    *,
    n_frames: int,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Score one sequence with CLEAR MOT ID switches / MOTA and IDF1."""
    fp = 0
    fn = 0
    id_switches = 0
    frag = 0
    n_gt_boxes = 0
    n_hyp_boxes = 0
    last_match: dict[int, int] = {}
    previously_tracked: dict[int, bool] = {}
    overlap_counts: dict[tuple[int, int], int] = defaultdict(int)
    gt_id_boxes: dict[int, int] = defaultdict(int)
    hyp_id_boxes: dict[int, int] = defaultdict(int)

    for frame in range(1, n_frames + 1):
        gt_objs = gt_frames.get(frame, [])
        hyp_objs = hyp_frames.get(frame, [])
        n_gt_boxes += len(gt_objs)
        n_hyp_boxes += len(hyp_objs)
        for obj in gt_objs:
            gt_id_boxes[int(obj["id"])] += 1
        for obj in hyp_objs:
            hyp_id_boxes[int(obj["id"])] += 1

        pairs = match_frame(
            [np.asarray(o["xyxy"], dtype=np.float64) for o in gt_objs],
            [np.asarray(o["xyxy"], dtype=np.float64) for o in hyp_objs],
            iou_threshold=iou_threshold,
            gt_ids=[int(o["id"]) for o in gt_objs],
            hyp_ids=[int(o["id"]) for o in hyp_objs],
            prev_match=last_match,
        )
        matched_gt = {i for i, _ in pairs}
        matched_hyp = {j for _, j in pairs}
        fp += len(hyp_objs) - len(matched_hyp)
        fn += len(gt_objs) - len(matched_gt)

        matched_gt_ids: set[int] = set()
        for gi, hj in pairs:
            gt_id = int(gt_objs[gi]["id"])
            hyp_id = int(hyp_objs[hj]["id"])
            matched_gt_ids.add(gt_id)
            overlap_counts[(gt_id, hyp_id)] += 1
            prev = last_match.get(gt_id)
            if prev is not None and prev != hyp_id:
                id_switches += 1
            if previously_tracked.get(gt_id) is False:
                frag += 1
            last_match[gt_id] = hyp_id
            previously_tracked[gt_id] = True
        for obj in gt_objs:
            gt_id = int(obj["id"])
            if gt_id not in matched_gt_ids and previously_tracked.get(gt_id) is True:
                previously_tracked[gt_id] = False

    idtp = _identity_true_positives(overlap_counts, gt_id_boxes, hyp_id_boxes)
    idfp = n_hyp_boxes - idtp
    idfn = n_gt_boxes - idtp
    denom = (2 * idtp) + idfp + idfn
    idf1 = float(2 * idtp / denom) if denom else 0.0
    mota = float(1.0 - (fn + fp + id_switches) / n_gt_boxes) if n_gt_boxes else 0.0
    return {
        "n_frames": n_frames,
        "n_gt_ids": len(gt_id_boxes),
        "n_gt_boxes": n_gt_boxes,
        "n_hyp_ids": len(hyp_id_boxes),
        "n_hyp_boxes": n_hyp_boxes,
        "iou_threshold": iou_threshold,
        "id_switches": id_switches,
        "frag": frag,
        "fp": fp,
        "fn": fn,
        "idtp": idtp,
        "idfp": idfp,
        "idfn": idfn,
        "idf1": round(idf1, 4),
        "mota": round(mota, 4),
    }


def _identity_true_positives(
    overlap_counts: dict[tuple[int, int], int],
    gt_id_boxes: dict[int, int],
    hyp_id_boxes: dict[int, int],
) -> int:
    gt_ids = sorted(gt_id_boxes)
    hyp_ids = sorted(hyp_id_boxes)
    if not gt_ids or not hyp_ids:
        return 0
    scores = np.zeros((len(gt_ids), len(hyp_ids)), dtype=np.float64)
    gt_index = {gid: i for i, gid in enumerate(gt_ids)}
    hyp_index = {hid: j for j, hid in enumerate(hyp_ids)}
    for (gid, hid), count in overlap_counts.items():
        scores[gt_index[gid], hyp_index[hid]] = float(count)
    pairs = linear_sum_assignment_max(scores)
    return int(sum(int(scores[i, j]) for i, j in pairs))
