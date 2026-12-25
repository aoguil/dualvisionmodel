"""Short-baseline image tracks for Studio overlays only."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PatchFrame:
    gray: np.ndarray
    points: np.ndarray
    usable: np.ndarray
    timestamp_us: int

    @classmethod
    def observe(cls, image, view, timestamp_us):
        pixels = np.asarray(view.points[:15] * view.size, np.float32)
        valid = (view.confidence[:15] * view.glare[:15] >= .48)
        valid &= ((pixels >= 0) & (pixels < view.size)).all(axis=1)
        return cls(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), pixels, valid, timestamp_us)

    def follow(self, previous):
        """Require a visible detector point and a reversible local match this frame."""
        matched = np.zeros(len(self.points), bool)
        result = self.points.copy()
        if (previous is None or previous.gray.shape != self.gray.shape
                or not 0 < self.timestamp_us - previous.timestamp_us <= 80000):
            return result, matched
        ids = np.flatnonzero(self.usable & previous.usable)
        if not len(ids):
            return result, matched
        seeds = previous.points[ids]
        # The two sensors have different focal lengths and preview scales.
        # Use the same face-relative window in both directions of the check.
        span = np.ptp(self.points[self.usable], axis=0).max()
        diameter = min(31, max(15, int(.25 * span) | 1))
        params = dict(winSize=(diameter, diameter), maxLevel=2,
                      criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, .03))
        forward, ok, error = cv2.calcOpticalFlowPyrLK(previous.gray, self.gray, seeds, None, **params)
        valid = ok.ravel().astype(bool) & np.isfinite(forward).all(axis=1)
        valid &= ((forward >= 0) & (forward < self.gray.shape[::-1])).all(axis=1)
        if not valid.any():
            return result, matched
        ids, seeds, forward = ids[valid], seeds[valid], forward[valid]
        back, ok, reverse_error = cv2.calcOpticalFlowPyrLK(self.gray, previous.gray, forward, None, **params)
        good = ok.ravel().astype(bool) & (np.linalg.norm(back - seeds, axis=1) <= .75)
        good &= (error.ravel()[valid] < 20.) & (reverse_error.ravel() < 20.)
        good &= np.linalg.norm(forward - self.points[ids], axis=1) <= np.clip(.04 * span, 1., 8.)
        matched[ids[good]] = True
        result[matched] = .5 * (forward[good] + self.points[matched])
        return result, matched
