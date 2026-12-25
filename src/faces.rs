//! Optional two-stage face restoration (YuNet detector + GFPGAN v1.4).
//!
//! Pure Rust: no OpenCV, no Python, no new crates. Detection runs on the
//! pre-upscale source image (capped to ~960 px). Landmarks are scaled up to
//! the post-SR output resolution and aligned to the FFHQ 512 template before
//! GFPGAN restoration and feathered blending.

use std::path::Path;

use anyhow::{anyhow, Result};
use ort::session::Session;
use ort::value::TensorRef;

use crate::upscaler::{self, Device};

pub const FACE_CROP_SIZE: usize = 512;
pub const YUNET_CONF_THRESHOLD: f32 = 0.70;
pub const YUNET_NMS_THRESHOLD: f32 = 0.30;
pub const MAX_DETECT_SIDE: usize = 960;
pub const DEFAULT_FACE_STRENGTH: f32 = 0.60;

/// Standard FFHQ 512x512 five-point landmark template.
/// Order: right eye, left eye, nose tip, right mouth corner, left mouth corner.
pub const FFHQ_512_TEMPLATE: [[f32; 2]; 5] = [
    [192.98138, 239.94708],
    [318.90277, 240.19360],
    [256.63416, 349.83390],
    [201.26117, 426.47604],
    [313.08905, 426.72260],
];

#[derive(Debug, Clone)]
pub struct DetectedFace {
    pub bbox: [f32; 4], // x, y, w, h
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Similarity2D {
    // Maps source point p to dst: dst = (a*p.x - b*p.y + tx, b*p.x + a*p.y + ty)
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity2D {
    /// Least-squares 2D similarity (scale + rotation + translation, no
    /// reflection) mapping `src` landmarks to `dst` landmarks.
    pub fn estimate(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> Option<Self> {
        // Solve normal equations for a,b,tx,ty.
        // q_x = a*p_x - b*p_y + tx
        // q_y = b*p_x + a*p_y + ty
        let n = src.len() as f64;
        if n < 2.0 {
            return None;
        }
        // Matrix for [a,b,tx,ty]:
        // [sum(px^2+py^2), 0, sum(px), sum(py)? ...]
        // Let's build 4x4 normal equations.
        // Equations:
        // a*px - b*py + tx = qx
        // b*px + a*py + ty = qy
        // Rearranged columns: a, b, tx, ty.
        // For each sample two rows:
        // row1: [px, -py, 1, 0] dot [a,b,tx,ty] = qx
        // row2: [py,  px, 0, 1] dot [...] = qy
        // Normal: A^T A x = A^T b.
        let mut ata = [[0.0f64; 4]; 4];
        let mut atb = [0.0f64; 4];
        for (p, q) in src.iter().zip(dst.iter()) {
            let px = p[0] as f64;
            let py = p[1] as f64;
            let qx = q[0] as f64;
            let qy = q[1] as f64;
            // row1
            let r1 = [px, -py, 1.0, 0.0];
            let v1 = qx;
            for i in 0..4 {
                atb[i] += r1[i] * v1;
                for j in 0..4 {
                    ata[i][j] += r1[i] * r1[j];
                }
            }
            // row2
            let r2 = [py, px, 0.0, 1.0];
            let v2 = qy;
            for i in 0..4 {
                atb[i] += r2[i] * v2;
                for j in 0..4 {
                    ata[i][j] += r2[i] * r2[j];
                }
            }
        }
        // Solve 4x4 linear system via Gaussian elimination.
        let mut a = [[0.0f64; 5]; 4];
        for i in 0..4 {
            for j in 0..4 {
                a[i][j] = ata[i][j];
            }
            a[i][4] = atb[i];
        }
        // Gaussian elimination with partial pivot.
        for col in 0..4 {
            // pivot
            let mut piv = col;
            let mut best = a[col][col].abs();
            for r in col + 1..4 {
                if a[r][col].abs() > best {
                    best = a[r][col].abs();
                    piv = r;
                }
            }
            if best < 1e-12 {
                return None;
            }
            if piv != col {
                a.swap(col, piv);
            }
            let pv = a[col][col];
            for j in col..5 {
                a[col][j] /= pv;
            }
            for r in 0..4 {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                if factor != 0.0 {
                    for j in col..5 {
                        a[r][j] -= factor * a[col][j];
                    }
                }
            }
        }
        let acoef = a[0][4];
        let bcoef = a[1][4];
        let tx = a[2][4];
        let ty = a[3][4];
        // scale check
        let scale = (acoef * acoef + bcoef * bcoef).sqrt();
        if !scale.is_finite() || scale < 1e-8 {
            return None;
        }
        Some(Self {
            a: acoef,
            b: bcoef,
            tx,
            ty,
        })
    }

    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let px = p[0] as f64;
        let py = p[1] as f64;
        let x = self.a * px - self.b * py + self.tx;
        let y = self.b * px + self.a * py + self.ty;
        [x as f32, y as f32]
    }

    pub fn inverse(&self) -> Option<Self> {
        let scale2 = self.a * self.a + self.b * self.b;
        if scale2 < 1e-12 {
            return None;
        }
        // src = (1/s^2) * [a, b; -b, a] applied to (dst - t)? 
        // dst = R_scaled src + t, where R_scaled = [[a,-b],[b,a]].
        // src = R_scaled^{-1} (dst - t) = (1/s^2) [[a, b],[-b, a]] (dst - t)
        // = [[a/s^2, b/s^2],[-b/s^2, a/s^2]] dst - [[a/s^2,b/s^2],[-b/s^2,a/s^2]] t
        // src.x = (a*(dst.x-tx) + b*(dst.y-ty)) / scale2
        //       = (a/scale2)*dst.x + (b/scale2)*dst.y - (a*tx + b*ty)/scale2
        // src.y = (-b*(dst.x-tx) + a*(dst.y-ty)) / scale2
        //       = (-b/scale2)*dst.x + (a/scale2)*dst.y - (-b*tx + a*ty)/scale2
        let ai = self.a / scale2;
        let bi = self.b / scale2;
        let tx_i = -(self.a * self.tx + self.b * self.ty) / scale2;
        let ty_i = -(-self.b * self.tx + self.a * self.ty) / scale2;
        // Represent in same (a,b,tx,ty) convention: dst = [[a,-b],[b,a]] src + t.
        // For inverse we need a',b' such that src = [[a',-b'],[b',a']] dst + t'.
        // a'=ai, b'=-bi? Since convention src.x = a'*dst.x - b'*dst.y + tx'.
        // We have src.x = ai*dst.x + bi*dst.y + tx_i. So -b' = bi => b' = -bi. And a'=ai.
        // src.y = -bi*dst.x + ai*dst.y + ty_i. Convention: b'*dst.x + a'*dst.y + ty' = -bi*dst.x + ai*dst.y. OK b'=-bi. Good.
        Some(Self {
            a: ai,
            b: -bi,
            tx: tx_i,
            ty: ty_i,
        })
    }
}

pub struct YuNetDetector {
    session: Session,
    device_label: String,
    conf_threshold: f32,
}

impl YuNetDetector {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let (session, label) = upscaler::load_session_on_device(path, device)?;
        Ok(Self {
            session,
            device_label: label,
            conf_threshold: YUNET_CONF_THRESHOLD,
        })
    }

    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    pub fn detect_faces(&mut self, rgb: &[u8], width: usize, height: usize) -> Result<Vec<DetectedFace>> {
        if width == 0 || height == 0 {
            return Ok(Vec::new());
        }
        // Scale to max side.
        let scale = (MAX_DETECT_SIDE as f32 / (width.max(height) as f32)).min(1.0);
        let (sw, sh) = (
            ((width as f32 * scale).round() as usize).max(1),
            ((height as f32 * scale).round() as usize).max(1),
        );
        // Resize rgb -> sw x sh (bilinear).
        let resized_rgb = if sw == width && sh == height {
            rgb.to_vec()
        } else {
            resize_rgb_bilinear(rgb, width, height, sw, sh)
        };

        // Pad to multiple of 32.
        let pw = ((sw + 31) / 32) * 32;
        let ph = ((sh + 31) / 32) * 32;

        // Build NCHW BGR f32.
        let mut nchw = vec![0.0f32; 3 * ph * pw];
        for y in 0..sh {
            for x in 0..sw {
                let src_idx = (y * sw + x) * 3;
                let r = resized_rgb[src_idx] as f32;
                let g = resized_rgb[src_idx + 1] as f32;
                let b = resized_rgb[src_idx + 2] as f32;
                // plane 0 = B, plane 1 = G, plane 2 = R
                nchw[0 * ph * pw + y * pw + x] = b;
                nchw[1 * ph * pw + y * pw + x] = g;
                nchw[2 * ph * pw + y * pw + x] = r;
            }
        }

        // Run session. Need to get 12 outputs.
        let tensor = TensorRef::from_array_view(([1usize, 3, ph, pw], &nchw[..]))
            .map_err(|e| anyhow!("Failed to create YuNet input tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => tensor])
            .map_err(|e| anyhow!("YuNet inference failed: {e}"))?;

        // Collect outputs by name.
        let get_out = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let o = outputs
                .get(name)
                .ok_or_else(|| anyhow!("YuNet output '{name}' not found"))?;
            let (shape, data) = o
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Failed to read YuNet output '{name}': {e}"))?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            Ok((dims, data.to_vec()))
        };

        let strides = [8usize, 16, 32];
        let mut candidates: Vec<DetectedFace> = Vec::new();
        for &stride in &strides {
            let (cls_dims, cls_data) = get_out(&format!("cls_{stride}"))?;
            let (_obj_dims, obj_data) = get_out(&format!("obj_{stride}"))?;
            let (_bbox_dims, bbox_data) = get_out(&format!("bbox_{stride}"))?;
            let (_kps_dims, kps_data) = get_out(&format!("kps_{stride}"))?;

            let cols = pw / stride;
            let rows = ph / stride;
            let n = rows * cols;
            // cls_data shape [1, n, 1] -> n
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    if idx >= n {
                        break;
                    }
                    let cls_score = cls_data[idx].clamp(0.0, 1.0);
                    // obj_data may be [n] or [n,1]
                    let obj_score = {
                        // index carefully
                        let o = if obj_data.len() == n {
                            obj_data[idx]
                        } else if obj_data.len() >= (idx + 1) {
                            obj_data[idx]
                        } else {
                            0.0
                        };
                        o.clamp(0.0, 1.0)
                    };
                    let score = (cls_score * obj_score).sqrt();
                    if score < self.conf_threshold {
                        continue;
                    }
                    // bbox
                    let bbase = idx * 4;
                    if bbase + 3 >= bbox_data.len() {
                        continue;
                    }
                    let bx = bbox_data[bbase];
                    let by = bbox_data[bbase + 1];
                    let bw = bbox_data[bbase + 2];
                    let bh = bbox_data[bbase + 3];
                    let cx = (c as f32 + bx) * stride as f32;
                    let cy = (r as f32 + by) * stride as f32;
                    let w = bw.exp() * stride as f32;
                    let h = bh.exp() * stride as f32;
                    if !w.is_finite() || !h.is_finite() || w < 4.0 || h < 4.0 {
                        continue;
                    }
                    let x1 = cx - w / 2.0;
                    let y1 = cy - h / 2.0;
                    // landmarks
                    let kbase = idx * 10;
                    if kbase + 9 >= kps_data.len() {
                        continue;
                    }
                    let mut landmarks = [[0.0f32; 2]; 5];
                    for nlm in 0..5 {
                        let lx = (kps_data[kbase + 2 * nlm] + c as f32) * stride as f32;
                        let ly = (kps_data[kbase + 2 * nlm + 1] + r as f32) * stride as f32;
                        landmarks[nlm] = [lx, ly];
                    }
                    // Scale back to original coords.
                    let inv_scale = 1.0 / scale;
                    let x1o = x1 * inv_scale;
                    let y1o = y1 * inv_scale;
                    let wo = w * inv_scale;
                    let ho = h * inv_scale;
                    if wo < 20.0 || ho < 20.0 {
                        continue;
                    }
                    let mut lm_o = landmarks;
                    for p in &mut lm_o {
                        p[0] *= inv_scale;
                        p[1] *= inv_scale;
                    }
                    candidates.push(DetectedFace {
                        bbox: [x1o, y1o, wo, ho],
                        landmarks: lm_o,
                        score,
                    });
                }
            }
            let _ = cls_dims;
        }

        // NMS IoU 0.3
        let mut sorted = candidates;
        sorted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        let mut kept: Vec<DetectedFace> = Vec::new();
        for cand in sorted {
            let mut suppress = false;
            for k in &kept {
                if iou(&cand.bbox, &k.bbox) > YUNET_NMS_THRESHOLD {
                    suppress = true;
                    break;
                }
            }
            if !suppress {
                kept.push(cand);
            }
        }
        Ok(kept)
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ax2 = a[0] + a[2];
    let ay2 = a[1] + a[3];
    let bx2 = b[0] + b[2];
    let by2 = b[1] + b[3];
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let area_a = a[2] * a[3];
    let area_b = b[2] * b[3];
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Decode a raw GFPGAN `[1,3,512,512]` float32 tensor (range `-1..1`)
/// into interleaved RGB `u8`, sanitizing non-finite and out-of-range values
/// by falling back to the corresponding input (upscaled SR) pixel.
pub fn decode_gfpgan_output(data: &[f32], crop: &[f32]) -> Result<Vec<u8>, anyhow::Error> {
    if data.len() != 3 * FACE_CROP_SIZE * FACE_CROP_SIZE {
        return Err(anyhow!("GFPGAN output size mismatch"));
    }
    if crop.len() != 3 * FACE_CROP_SIZE * FACE_CROP_SIZE {
        return Err(anyhow!("GFPGAN crop size mismatch"));
    }
    let mut out = vec![0u8; FACE_CROP_SIZE * FACE_CROP_SIZE * 3];
    for y in 0..FACE_CROP_SIZE {
        for x in 0..FACE_CROP_SIZE {
            let pi = y * FACE_CROP_SIZE + x;
            for c in 0..3 {
                let v = data[c * FACE_CROP_SIZE * FACE_CROP_SIZE + pi];
                let fallback_norm = crop[c * FACE_CROP_SIZE * FACE_CROP_SIZE + pi];
                let fallback_u = ((fallback_norm.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let u = if !v.is_finite() || v.abs() > 1.05 {
                    fallback_u
                } else {
                    let v = v.clamp(-1.0, 1.0);
                    ((v + 1.0) * 0.5 * 255.0).round().clamp(0.0, 255.0) as u8
                };
                out[pi * 3 + c] = u;
            }
        }
    }
    Ok(out)
}

pub struct GfpganRestorer {
    session: Session,
    device_label: String,
}

impl GfpganRestorer {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let (session, label) = upscaler::load_session_on_device(path, device)?;
        Ok(Self {
            session,
            device_label: label,
        })
    }

    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    /// Input: NCHW f32 normalized -1..1, length 3*512*512.
    /// Output: interleaved RGB u8, length 512*512*3.
    pub fn restore_crop(&mut self, crop: &[f32]) -> Result<Vec<u8>> {
        if crop.len() != 3 * FACE_CROP_SIZE * FACE_CROP_SIZE {
            return Err(anyhow!(
                "GFPGAN crop has {} floats, expected {}",
                crop.len(),
                3 * FACE_CROP_SIZE * FACE_CROP_SIZE
            ));
        }
        let tensor = TensorRef::from_array_view(([1usize, 3, FACE_CROP_SIZE, FACE_CROP_SIZE], crop))
            .map_err(|e| anyhow!("Failed to create GFPGAN input tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => tensor])
            .map_err(|e| anyhow!("GFPGAN inference failed: {e}"))?;
        let o = outputs
            .get("output")
            .ok_or_else(|| anyhow!("GFPGAN output 'output' not found"))?;
        let (shape, data) = o
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to read GFPGAN output: {e}"))?;
        let dims: Vec<i64> = shape.iter().copied().collect();
        if dims != [1, 3, FACE_CROP_SIZE as i64, FACE_CROP_SIZE as i64] {
            return Err(anyhow!("Unexpected GFPGAN output shape {dims:?}"));
        }
        if data.len() != 3 * FACE_CROP_SIZE * FACE_CROP_SIZE {
            return Err(anyhow!("GFPGAN output size mismatch"));
        }
        // NCHW -1..1 -> interleaved RGB 0..255, with non-finite and
        // out-of-range values falling back to the underlying SR pixel.
        let out = decode_gfpgan_output(data, crop)?;
        Ok(out)
    }
}

pub struct FaceEnhancer {
    pub detector: YuNetDetector,
    pub restorer: GfpganRestorer,
    pub device_label: String,
}

impl FaceEnhancer {
    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    /// Load the installed face pack (YuNet + GFPGAN) on `device`.
    pub fn load(device: Device) -> Result<Self> {
        let paths = crate::downloader::installed_face_pack_paths()
            .ok_or_else(|| anyhow!("Face pack is not installed"))?;
        Self::load_from_paths(&paths.0, &paths.1, device)
    }

    pub fn load_from_paths(
        detector_path: &Path,
        restorer_path: &Path,
        device: Device,
    ) -> Result<Self> {
        let detector = YuNetDetector::load(detector_path, device)?;
        let label = detector.device_label().to_string();
        let restorer = GfpganRestorer::load(restorer_path, device)?;
        Ok(Self {
            detector,
            restorer,
            device_label: label,
        })
    }

    pub fn enhance_frame(
        &mut self,
        src_rgb: &[u8],
        src_w: usize,
        src_h: usize,
        dst_rgb: &mut [u8],
        dst_w: usize,
        dst_h: usize,
        strength: f32,
    ) -> Result<usize> {
        if strength <= 0.0 {
            return Ok(0);
        }
        let faces = self.detector.detect_faces(src_rgb, src_w, src_h)?;
        if faces.is_empty() {
            return Ok(0);
        }
        let sx = dst_w as f32 / src_w as f32;
        let sy = dst_h as f32 / src_h as f32;
        let mut count = 0usize;
        let mask = feather_mask_512();
        for face in &faces {
            let mut lm = face.landmarks;
            for p in &mut lm {
                p[0] *= sx;
                p[1] *= sy;
            }
            let align = match Similarity2D::estimate(&lm, &FFHQ_512_TEMPLATE) {
                Some(t) => t,
                None => continue,
            };
            let inv = match align.inverse() {
                Some(i) => i,
                None => continue,
            };
            // Warp crop from dst (post-SR) into template normalized space.
            let mut crop = vec![0.0f32; 3 * FACE_CROP_SIZE * FACE_CROP_SIZE];
            warp_face_crop_into(dst_rgb, dst_w, dst_h, &inv, &mut crop);
            // Restore.
            let restored = match self.restorer.restore_crop(&crop) {
                Ok(r) => r,
                Err(_) => continue,
            };
            // Blend back.
            blend_restored(dst_rgb, dst_w, dst_h, &inv, &restored, &mask, strength);
            count += 1;
        }
        Ok(count)
    }
}

pub fn warp_face_crop_into(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    transform: &Similarity2D, // maps template coord -> src coord
    out: &mut [f32],
) {
    let size = FACE_CROP_SIZE;
    for qy in 0..size {
        for qx in 0..size {
            // sample at pixel center
            let p = transform.apply([qx as f32 + 0.5, qy as f32 + 0.5]);
            let (r, g, b) = sample_bilinear_rgb(src_rgb, src_w, src_h, p[0], p[1]);
            let pi = qy * size + qx;
            out[0 * size * size + pi] = (r as f32 / 255.0) * 2.0 - 1.0;
            out[1 * size * size + pi] = (g as f32 / 255.0) * 2.0 - 1.0;
            out[2 * size * size + pi] = (b as f32 / 255.0) * 2.0 - 1.0;
        }
    }
}

fn sample_bilinear_rgb(src: &[u8], w: usize, h: usize, x: f32, y: f32) -> (u8, u8, u8) {
    if w == 0 || h == 0 {
        return (0, 0, 0);
    }
    let x = x.clamp(0.0, (w as f32) - 1.0);
    let y = y.clamp(0.0, (h as f32) - 1.0);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let mut rgb = [0.0f32; 3];
    for (i, &yy) in [y0, y1].iter().enumerate() {
        for (j, &xx) in [x0, x1].iter().enumerate() {
            let weight = (if i == 0 { 1.0 - fy } else { fy }) * (if j == 0 { 1.0 - fx } else { fx });
            let idx = (yy * w + xx) * 3;
            for c in 0..3 {
                rgb[c] += src[idx + c] as f32 * weight;
            }
        }
    }
    (
        rgb[0].round().clamp(0.0, 255.0) as u8,
        rgb[1].round().clamp(0.0, 255.0) as u8,
        rgb[2].round().clamp(0.0, 255.0) as u8,
    )
}

fn blend_restored(
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    inv_align: &Similarity2D, // maps template -> dst
    restored: &[u8],
    mask: &[f32],
    strength: f32,
) {
    let size = FACE_CROP_SIZE;
    // Inverse gather: walk every destination pixel in the transformed face
    // region and sample the restored crop + feather mask with bilinear
    // interpolation. Forward scatter (writing one rounded destination per
    // template pixel) leaves holes and creates a stippled moire grid.
    let align = match inv_align.inverse() {
        Some(t) => t,
        None => return,
    };
    // Bounding box of the transformed template square in destination space.
    let corners = [(0.0f32, 0.0f32), (size as f32, 0.0), (0.0, size as f32), (size as f32, size as f32)];
    let mut min_x = dst_w as f32;
    let mut max_x = 0.0f32;
    let mut min_y = dst_h as f32;
    let mut max_y = 0.0f32;
    for (cx, cy) in &corners {
        let p = inv_align.apply([*cx, *cy]);
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let x0 = (min_x.floor() as isize).clamp(0, dst_w as isize - 1);
    let x1 = (max_x.ceil() as isize).clamp(0, dst_w as isize - 1);
    let y0 = (min_y.floor() as isize).clamp(0, dst_h as isize - 1);
    let y1 = (max_y.ceil() as isize).clamp(0, dst_h as isize - 1);
    for py in y0..=y1 {
        for px in x0..=x1 {
            let tc = align.apply([px as f32 + 0.5, py as f32 + 0.5]);
            let tx = tc[0];
            let ty = tc[1];
            if tx < 0.0 || ty < 0.0 || tx >= size as f32 || ty >= size as f32 {
                continue;
            }
            // bilinear sample restored RGB
            let x0t = tx.floor() as usize;
            let y0t = ty.floor() as usize;
            let x1t = (x0t + 1).min(size - 1);
            let y1t = (y0t + 1).min(size - 1);
            let fx = tx - x0t as f32;
            let fy = ty - y0t as f32;
            let mut rest = [0.0f32; 3];
            for (i, &yy) in [y0t, y1t].iter().enumerate() {
                for (j, &xx) in [x0t, x1t].iter().enumerate() {
                    let w = (if i == 0 { 1.0 - fy } else { fy }) * (if j == 0 { 1.0 - fx } else { fx });
                    let qi = (yy * size + xx) * 3;
                    for c in 0..3 {
                        rest[c] += restored[qi + c] as f32 * w;
                    }
                }
            }
            // bilinear sample mask
            let mut m = 0.0f32;
            for (i, &yy) in [y0t, y1t].iter().enumerate() {
                for (j, &xx) in [x0t, x1t].iter().enumerate() {
                    let w = (if i == 0 { 1.0 - fy } else { fy }) * (if j == 0 { 1.0 - fx } else { fx });
                    m += mask[yy * size + xx] * w;
                }
            }
            m *= strength;
            if m <= 0.0 {
                continue;
            }
            let om = 1.0 - m;
            let pi = (py as usize * dst_w + px as usize) * 3;
            for c in 0..3 {
                let orig = dst[pi + c] as f32;
                let v = (orig * om + rest[c] * m).round().clamp(0.0, 255.0) as u8;
                dst[pi + c] = v;
            }
        }
    }
}

pub fn feather_mask_512() -> Vec<f32> {
    let size = FACE_CROP_SIZE;
    let mut mask = vec![0.0f32; size * size];
    let cx = (size as f32 - 1.0) * 0.5;
    let cy = (size as f32 - 1.0) * 0.5;
    let rx = size as f32 * 0.5;
    let ry = size as f32 * 0.5;
    for y in 0..size {
        for x in 0..size {
            let dx = (x as f32 - cx) / rx;
            let dy = (y as f32 - cy) / ry;
            let r = (dx * dx + dy * dy).sqrt();
            let v = if r >= 1.0 {
                0.0
            } else {
                0.5 * (1.0 + (std::f32::consts::PI * r).cos())
            };
            mask[y * size + x] = v.clamp(0.0, 1.0);
        }
    }
    mask
}

fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    for y in 0..dh {
        for x in 0..dw {
            let sx = (x as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let sy = (y as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5;
            let (r, g, b) = sample_bilinear_rgb(src, sw, sh, sx, sy);
            let idx = (y * dw + x) * 3;
            out[idx] = r;
            out[idx + 1] = g;
            out[idx + 2] = b;
        }
    }
    out
}

// Unit tests.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_roundtrip() {
        // Translate + rotate + scale landmarks.
        let src: [[f32; 2]; 5] = [
            [10.0, 10.0],
            [20.0, 10.0],
            [15.0, 20.0],
            [10.0, 30.0],
            [20.0, 30.0],
        ];
        // Apply a known similarity to get dst.
        let a = 1.5f32;
        let b = 0.3f32;
        let tx = 5.0f32;
        let ty = -3.0f32;
        let mut dst = [[0.0f32; 2]; 5];
        for i in 0..5 {
            dst[i][0] = a * src[i][0] - b * src[i][1] + tx;
            dst[i][1] = b * src[i][0] + a * src[i][1] + ty;
        }
        let t = Similarity2D::estimate(&src, &dst).unwrap();
        // Round-trip: apply inverse to dst should recover src.
        let inv = t.inverse().unwrap();
        let mut maxerr = 0.0f32;
        for i in 0..5 {
            let p = inv.apply(dst[i]);
            let err = ((p[0] - src[i][0]).powi(2) + (p[1] - src[i][1]).powi(2)).sqrt();
            maxerr = maxerr.max(err);
        }
        assert!(maxerr < 0.05, "roundtrip err {maxerr}");
    }

    #[test]
    fn feather_mask_bounds() {
        let m = feather_mask_512();
        // center ~1
        let c = m[256 * 512 + 256];
        assert!(c > 0.95, "center {c}");
        // edges 0
        assert_eq!(m[0], 0.0);
        assert_eq!(m[512 * 512 - 1], 0.0);
        // clamped
        for v in &m {
            assert!(*v >= 0.0 && *v <= 1.0);
        }
    }

    #[test]
    fn blend_strength_zero_identity() {
        // Build a tiny dst and a dummy restored; with strength 0, enhance_frame returns 0
        // and does not touch dst. We test blend_restored with strength 0? blend_restored
        // multiplies mask*strength => 0 => skip all. So dst unchanged.
        let mut dst = vec![123u8; 8 * 8 * 3];
        let orig = dst.clone();
        let restored = vec![0u8; 512 * 512 * 3];
        let mask = feather_mask_512();
        // Need a transform; use identity-ish.
        let t = Similarity2D { a: 1.0, b: 0.0, tx: 0.0, ty: 0.0 };
        let inv = t.inverse().unwrap();
        blend_restored(&mut dst, 8, 8, &inv, &restored, &mask, 0.0);
        assert_eq!(dst, orig);
    }

    #[test]
    fn decode_sanitizes_nonfinite_and_oor() {
        let size = FACE_CROP_SIZE;
        let mut data = vec![0.0f32; 3 * size * size];
        // Fill with NaN, Inf, -5, 5, and a normal value.
        for i in 0..data.len() {
            data[i] = match i % 5 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => -5.0,
                3 => 5.0,
                _ => 0.0,
            };
        }
        // crop mid-tone normalized ~0.2
        let crop = vec![0.2f32; 3 * size * size];
        let out = decode_gfpgan_output(&data, &crop).unwrap();
        // fallback for bad values should be crop's decoded byte, not 0 or 255.
        let fallback_byte = ((0.2f32.clamp(-1.0,1.0)+1.0)*0.5*255.0).round() as u8;
        // first pixel channel 0 is NaN -> fallback
        assert_eq!(out[0], fallback_byte);
        // no pure black/white speckle from bad values: check that bytes are either fallback or normal 128 (for 0.0 -> 127.5->128? (0+1)/2*255=127.5 round 128)
        for &b in &out {
            assert!(b == fallback_byte || b == 128, "unexpected byte {b}");
        }
        let _ = crop;
    }

    #[test]
    fn blend_inverse_gather_smooth() {
        let size = FACE_CROP_SIZE;
        let mut dst = vec![100u8; size * size * 3];
        let mut restored = vec![100u8; size * size * 3];
        // Make restored a smooth gradient.
        for y in 0..size {
            for x in 0..size {
                let v = ((x + y) % 256) as u8;
                restored[(y*size+x)*3] = v;
                restored[(y*size+x)*3+1] = v;
                restored[(y*size+x)*3+2] = v;
            }
        }
        let mask = feather_mask_512();
        let t = Similarity2D { a: (size as f64 / size as f64), b: 0.0, tx: 0.0, ty: 0.0 };
        // identity scale 1: template maps to dst 1:1
        let inv = t.inverse().unwrap();
        blend_restored(&mut dst, size, size, &inv, &restored, &mask, 1.0);
        // neighbor delta on center patch should be low (smooth gradient, no holes)
        let patch = 64usize;
        let off = (size - patch) / 2;
        let mut spike_sum = 0.0f64;
        let mut n = 0usize;
        for y in off..off+patch {
            for x in off..off+patch {
                let idx = (y*size+x)*3;
                let v = dst[idx] as f32;
                let mut nb = [0.0f32;4];
                let mut cnt = 0usize;
                if x > 0 { nb[cnt]=dst[(y*size+(x-1))*3] as f32; cnt+=1; }
                if x+1 < size { nb[cnt]=dst[(y*size+(x+1))*3] as f32; cnt+=1; }
                if y > 0 { nb[cnt]=dst[((y-1)*size+x)*3] as f32; cnt+=1; }
                if y+1 < size { nb[cnt]=dst[((y+1)*size+x)*3] as f32; cnt+=1; }
                let avg: f32 = nb[..cnt].iter().sum::<f32>() / cnt as f32;
                spike_sum += (v - avg).abs() as f64;
                n += 1;
            }
        }
        let delta = spike_sum / n as f64;
        assert!(delta < 5.0, "neighbor delta too high: {delta}");
        // center pixels should have changed from original (100) due to blend
        let center = (size/2*size+size/2)*3;
        assert_ne!(dst[center], 100);
    }

    #[test]
    fn nms_suppresses_duplicates() {
        // Two overlapping boxes + one separate.
        let a = DetectedFace {
            bbox: [0.0, 0.0, 10.0, 10.0],
            landmarks: [[0.0; 2]; 5],
            score: 0.9,
        };
        let b = DetectedFace {
            bbox: [2.0, 2.0, 10.0, 10.0],
            landmarks: [[0.0; 2]; 5],
            score: 0.8,
        };
        let c = DetectedFace {
            bbox: [100.0, 100.0, 10.0, 10.0],
            landmarks: [[0.0; 2]; 5],
            score: 0.7,
        };
        let mut cands = vec![a, b, c];
        cands.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
        let mut kept: Vec<DetectedFace> = Vec::new();
        for cand in cands {
            let mut suppress = false;
            for k in &kept {
                if iou(&cand.bbox, &k.bbox) > YUNET_NMS_THRESHOLD {
                    suppress = true;
                    break;
                }
            }
            if !suppress {
                kept.push(cand);
            }
        }
        assert_eq!(kept.len(), 2);
    }
}
