/* Motion analysis metrics for RV1126B dualvisiond /motion page (zero-CDN).
 *
 * Exposes browser global:
 *   window.MotionMetrics = { sample, summarize }
 *
 * Definitions:
 * - Position proxy (x, y, z in cam0 mm):
 *     Arithmetic mean of the fixed 4-point rigid upper-face eye-canthus
 *     reference set P0..P3 (indices [0, 1, 2, 3]: left inner/outer canthus,
 *     right inner/outer canthus) from /api/status `points_3d`.
 *     Every point in [0, 1, 2, 3] MUST be jointly triangulated
 *     (`source === 1`, NIR25_SOURCE_TRIANGULATED) with finite 3D coordinates.
 *     Missing points (`source === 0`) and template-filled points (`source === 2`)
 *     are rejected; if any of P0..P3 is unavailable, x, y, z are all null.
 *     Using a fixed 4-point reference prevents artificial centroid step jumps
 *     caused by landmark subset changes, and excludes mouth/jaw expression
 *     points (P9..P12) as well as 2D display-filtered overlays (cam0_uv/cam1_uv).
 * - Head pose (yaw, pitch, roll in degrees):
 *     From `head_pose.{yaw_deg,pitch_deg,roll_deg}` only when
 *     `head_pose.valid === true`; otherwise null.
 * - count:
 *     Number of triangulated (source === 1, finite xyz_mm) 3D points in
 *     `points_3d` (fallback to `safety.skull_common_count` if `points_3d` is
 *     absent); null if neither is available.
 * - rms:
 *     `safety.reproj_rmse_px` (px) only when `safety.reproj_valid === true`
 *     and finite >= 0; otherwise null.
 * - skew, fps, seq, t:
 *     `sync_delta_ms` (>= 0), `fps` (>= 0), `seq` (>= 0), and
 *     `timestamp_us / 1000` (device monotonic time in ms, >= 0); null when
 *     missing or non-finite.
 * - summarize(samples) -> { frames, durationMs, validPct, jitterMm }:
 *     * frames: sample count (0 if empty/non-array).
 *     * durationMs: span (lastT - firstT) across finite sample timestamps in
 *       ms (0 when empty; null when frames > 0 have no valid timestamps or
 *       timestamps go backward overall).
 *     * validPct: percentage [0, 100] of samples with finite (x, y, z) (0 when
 *       empty).
 *     * jitterMm: median 3D Euclidean step length (mm) across adjacent samples
 *       (samples[i-1], samples[i]) where both have finite (x, y, z) (skipping
 *       duplicate/backward seq or backward timestamps). Null when no adjacent
 *       valid pair exists. This measures frame-to-frame proxy step stability,
 *       NOT absolute 3D accuracy against ground truth.
 */
(function (root) {
  "use strict";

  var TRIANGULATED_SOURCE = 1;
  var UPPER_FACE_REF_INDICES = [0, 1, 2, 3];

  function finiteOrNull(v) {
    return typeof v === "number" && Number.isFinite(v) ? v : null;
  }

  function nonNegativeOrNull(v) {
    return typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;
  }

  function validXyz(pt) {
    if (!pt || typeof pt !== "object" || pt.source !== TRIANGULATED_SOURCE) {
      return null;
    }
    var xyz = pt.xyz_mm;
    if (!Array.isArray(xyz) || xyz.length < 3) {
      return null;
    }
    var x = finiteOrNull(xyz[0]);
    var y = finiteOrNull(xyz[1]);
    var z = finiteOrNull(xyz[2]);
    if (x === null || y === null || z === null) {
      return null;
    }
    return [x, y, z];
  }

  function estimateUpperFaceProxy(points3d) {
    if (!Array.isArray(points3d)) {
      return null;
    }
    var sx = 0;
    var sy = 0;
    var sz = 0;
    var n = UPPER_FACE_REF_INDICES.length;
    for (var i = 0; i < n; i++) {
      var idx = UPPER_FACE_REF_INDICES[i];
      if (idx >= points3d.length) {
        return null;
      }
      var xyz = validXyz(points3d[idx]);
      if (xyz === null) {
        return null;
      }
      sx += xyz[0];
      sy += xyz[1];
      sz += xyz[2];
    }
    return [sx / n, sy / n, sz / n];
  }

  function countTriangulated(status) {
    var pts = status.points_3d;
    if (Array.isArray(pts) && pts.length > 0) {
      var n = 0;
      for (var i = 0; i < pts.length; i++) {
        if (validXyz(pts[i]) !== null) {
          n++;
        }
      }
      return n;
    }
    if (status.safety && typeof status.safety === "object") {
      return nonNegativeOrNull(status.safety.skull_common_count);
    }
    return null;
  }

  function sample(s) {
    if (!s || typeof s !== "object") {
      return {
        x: null,
        y: null,
        z: null,
        yaw: null,
        pitch: null,
        roll: null,
        count: null,
        rms: null,
        skew: null,
        fps: null,
        seq: null,
        t: null
      };
    }

    var proxy = estimateUpperFaceProxy(s.points_3d);
    var hp = s.head_pose && typeof s.head_pose === "object" && s.head_pose.valid === true
      ? s.head_pose
      : null;
    var sf = s.safety && typeof s.safety === "object" ? s.safety : null;
    var rms = sf && sf.reproj_valid === true ? nonNegativeOrNull(sf.reproj_rmse_px) : null;
    var tsUs = nonNegativeOrNull(s.timestamp_us);

    return {
      x: proxy ? proxy[0] : null,
      y: proxy ? proxy[1] : null,
      z: proxy ? proxy[2] : null,
      yaw: hp ? finiteOrNull(hp.yaw_deg) : null,
      pitch: hp ? finiteOrNull(hp.pitch_deg) : null,
      roll: hp ? finiteOrNull(hp.roll_deg) : null,
      count: countTriangulated(s),
      rms: rms,
      skew: nonNegativeOrNull(s.sync_delta_ms),
      fps: nonNegativeOrNull(s.fps),
      seq: nonNegativeOrNull(s.seq),
      t: tsUs !== null ? tsUs / 1000 : null
    };
  }

  function hasValidPos(item) {
    return !!(
      item &&
      typeof item === "object" &&
      finiteOrNull(item.x) !== null &&
      finiteOrNull(item.y) !== null &&
      finiteOrNull(item.z) !== null
    );
  }

  function median(values) {
    if (!values.length) {
      return null;
    }
    var sorted = values.slice().sort(function (a, b) {
      return a - b;
    });
    var mid = Math.floor(sorted.length / 2);
    if (sorted.length % 2 === 1) {
      return sorted[mid];
    }
    return (sorted[mid - 1] + sorted[mid]) * 0.5;
  }

  function summarize(samples) {
    if (!Array.isArray(samples) || samples.length === 0) {
      return {
        frames: 0,
        durationMs: 0,
        validPct: 0,
        jitterMm: null
      };
    }

    var frames = samples.length;
    var validCount = 0;
    var firstT = null;
    var lastT = null;
    var timeMonotonic = true;
    var steps = [];

    for (var i = 0; i < frames; i++) {
      var cur = samples[i];
      var curT = cur && typeof cur === "object" ? finiteOrNull(cur.t) : null;
      if (curT !== null) {
        if (firstT === null) {
          firstT = curT;
        } else if (curT < lastT) {
          timeMonotonic = false;
        }
        lastT = curT;
      }

      var curValid = hasValidPos(cur);
      if (curValid) {
        validCount++;
      }

      if (i > 0 && curValid) {
        var prev = samples[i - 1];
        if (hasValidPos(prev)) {
          var prevSeq = finiteOrNull(prev.seq);
          var curSeq = finiteOrNull(cur.seq);
          var prevT = finiteOrNull(prev.t);
          var seqOk = prevSeq === null || curSeq === null || curSeq > prevSeq;
          var timeOk = prevT === null || curT === null || curT >= prevT;
          if (seqOk && timeOk) {
            var step = Math.hypot(cur.x - prev.x, cur.y - prev.y, cur.z - prev.z);
            if (Number.isFinite(step)) {
              steps.push(step);
            }
          }
        }
      }
    }

    var durationMs = null;
    if (timeMonotonic && firstT !== null && lastT !== null && lastT >= firstT) {
      durationMs = lastT - firstT;
    }

    return {
      frames: frames,
      durationMs: durationMs,
      validPct: (validCount / frames) * 100,
      jitterMm: median(steps)
    };
  }

  var api = {
    sample: sample,
    summarize: summarize
  };

  if (typeof window !== "undefined") {
    window.MotionMetrics = api;
  } else if (root && typeof root === "object") {
    root.MotionMetrics = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : (typeof globalThis !== "undefined" ? globalThis : this));
