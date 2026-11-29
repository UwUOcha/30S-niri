use glam::{DMat3, DVec3, Mat3, Vec3};

/// CIE 1931 2-degree chromaticity coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chromaticity {
    pub x: f64,
    pub y: f64,
}

impl Chromaticity {
    pub const D65: Self = Self {
        x: 0.3127,
        y: 0.3290,
    };
    pub const ILLUMINANT_C: Self = Self { x: 0.310, y: 0.316 };
    pub const DCI_WHITE: Self = Self { x: 0.314, y: 0.351 };
    pub const EQUAL_ENERGY: Self = Self {
        x: 1.0 / 3.0,
        y: 1.0 / 3.0,
    };

    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.x >= 0.0
            && self.x <= 1.0
            && self.y > 0.0
            && self.y <= 1.0
            && (self.x + self.y) <= 1.0 + 1e-6
    }

    pub fn to_xyz(&self) -> DVec3 {
        let z = (1.0 - self.x - self.y).max(0.0);
        DVec3::new(self.x / self.y, 1.0, z / self.y)
    }

    pub fn approx_eq(&self, other: &Self, eps: f64) -> bool {
        (self.x - other.x).abs() <= eps && (self.y - other.y).abs() <= eps
    }
}

/// RGB primaries + white point in CIE 1931 xy chromaticity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Primaries {
    pub r: Chromaticity,
    pub g: Chromaticity,
    pub b: Chromaticity,
    pub w: Chromaticity,
}

impl Primaries {
    /// ITU-R BT.709 / sRGB.
    pub const SRGB: Self = Self {
        r: Chromaticity::new(0.640, 0.330),
        g: Chromaticity::new(0.300, 0.600),
        b: Chromaticity::new(0.150, 0.060),
        w: Chromaticity::D65,
    };

    /// ITU-R BT.470-6 System M (NTSC 1953 / PAL-M).
    pub const PAL_M: Self = Self {
        r: Chromaticity::new(0.670, 0.330),
        g: Chromaticity::new(0.210, 0.710),
        b: Chromaticity::new(0.140, 0.080),
        w: Chromaticity::ILLUMINANT_C,
    };

    /// ITU-R BT.601-7 625-line / PAL / SECAM.
    pub const PAL: Self = Self {
        r: Chromaticity::new(0.640, 0.330),
        g: Chromaticity::new(0.290, 0.600),
        b: Chromaticity::new(0.150, 0.060),
        w: Chromaticity::D65,
    };

    /// ITU-R BT.601-7 525-line / SMPTE 170M / NTSC.
    pub const NTSC: Self = Self {
        r: Chromaticity::new(0.630, 0.340),
        g: Chromaticity::new(0.310, 0.595),
        b: Chromaticity::new(0.155, 0.070),
        w: Chromaticity::D65,
    };

    /// Generic film (colour filters using Illuminant C).
    pub const GENERIC_FILM: Self = Self {
        r: Chromaticity::new(0.681, 0.319),
        g: Chromaticity::new(0.243, 0.692),
        b: Chromaticity::new(0.145, 0.049),
        w: Chromaticity::ILLUMINANT_C,
    };

    /// ITU-R BT.2020 / BT.2100.
    pub const BT2020: Self = Self {
        r: Chromaticity::new(0.708, 0.292),
        g: Chromaticity::new(0.170, 0.797),
        b: Chromaticity::new(0.131, 0.046),
        w: Chromaticity::D65,
    };

    /// CIE 1931 XYZ (special-cased exact identity in `rgb_to_xyz`).
    pub const CIE1931_XYZ: Self = Self {
        r: Chromaticity::new(1.0, 0.0),
        g: Chromaticity::new(0.0, 1.0),
        b: Chromaticity::new(0.0, 0.0),
        w: Chromaticity::EQUAL_ENERGY,
    };

    /// SMPTE RP 431-2 (DCI-P3 theatrical).
    pub const DCI_P3: Self = Self {
        r: Chromaticity::new(0.680, 0.320),
        g: Chromaticity::new(0.265, 0.690),
        b: Chromaticity::new(0.150, 0.060),
        w: Chromaticity::DCI_WHITE,
    };

    /// SMPTE EG 432-1 (Display P3, D65 white point).
    pub const DISPLAY_P3: Self = Self {
        r: Chromaticity::new(0.680, 0.320),
        g: Chromaticity::new(0.265, 0.690),
        b: Chromaticity::new(0.150, 0.060),
        w: Chromaticity::D65,
    };

    /// Adobe RGB (1998).
    pub const ADOBE_RGB: Self = Self {
        r: Chromaticity::new(0.640, 0.330),
        g: Chromaticity::new(0.210, 0.710),
        b: Chromaticity::new(0.150, 0.060),
        w: Chromaticity::D65,
    };

    pub fn is_cie1931_xyz(&self) -> bool {
        self.r.approx_eq(&Self::CIE1931_XYZ.r, 1e-5)
            && self.g.approx_eq(&Self::CIE1931_XYZ.g, 1e-5)
            && self.b.approx_eq(&Self::CIE1931_XYZ.b, 1e-5)
    }

    pub fn approx_eq(&self, other: &Self, eps: f64) -> bool {
        self.r.approx_eq(&other.r, eps)
            && self.g.approx_eq(&other.g, eps)
            && self.b.approx_eq(&other.b, eps)
            && self.w.approx_eq(&other.w, eps)
    }

    /// Returns `true` if primaries form a valid non-degenerate color space with invertible RGB↔XYZ.
    pub fn is_valid(&self) -> bool {
        if self.is_cie1931_xyz() {
            return self.w.is_valid();
        }
        if !(self.r.is_valid() && self.g.is_valid() && self.b.is_valid() && self.w.is_valid()) {
            return false;
        }
        self.rgb_to_xyz().is_some()
    }

    /// Computes the 3×3 linear RGB → CIE XYZ matrix in f64 (column-major).
    pub fn rgb_to_xyz(&self) -> Option<DMat3> {
        if self.is_cie1931_xyz() {
            return Some(DMat3::IDENTITY);
        }

        let xr = DVec3::new(self.r.x, self.r.y, 1.0 - self.r.x - self.r.y);
        let xg = DVec3::new(self.g.x, self.g.y, 1.0 - self.g.x - self.g.y);
        let xb = DVec3::new(self.b.x, self.b.y, 1.0 - self.b.x - self.b.y);
        let m = DMat3::from_cols(xr, xg, xb);

        let det = m.determinant();
        if !det.is_finite() || det.abs() < 1e-9 {
            return None;
        }

        let white_xyz = self.w.to_xyz();
        let s = m.inverse() * white_xyz;
        if !s.is_finite() || s.x <= 0.0 || s.y <= 0.0 || s.z <= 0.0 {
            return None;
        }

        let rgb_to_xyz = DMat3::from_cols(xr * s.x, xg * s.y, xb * s.z);
        if rgb_to_xyz.determinant().abs() < 1e-9 {
            return None;
        }
        Some(rgb_to_xyz)
    }

    /// Luminance weights (the Y row of RGB → XYZ).
    pub fn luminance_weights(&self) -> Vec3 {
        let m = self
            .rgb_to_xyz()
            .unwrap_or_else(|| Self::SRGB.rgb_to_xyz().unwrap());
        Vec3::new(m.x_axis.y as f32, m.y_axis.y as f32, m.z_axis.y as f32)
    }

    /// Computes exact `(rgb_to_oklab_lms, oklab_lms_to_rgb)` matrices for these primaries
    /// (column-major `Mat3` in D65 Oklab cone space).
    pub fn oklab_lms_matrices(&self) -> (Mat3, Mat3) {
        let rgb_to_xyz = self
            .rgb_to_xyz()
            .unwrap_or_else(|| Self::SRGB.rgb_to_xyz().unwrap());
        let adapt = bradford_adaptation_matrix(self.w, Chromaticity::D65);
        // Ottosson Oklab M1 (CIE XYZ D65 -> LMS), column-major.
        let m1 = DMat3::from_cols(
            DVec3::new(0.8189330101, 0.0329845436, 0.0482003018),
            DVec3::new(0.3618667424, 0.9293118715, 0.2643662691),
            DVec3::new(-0.1288597137, 0.0361456387, 0.6338517070),
        );
        let to_lms = m1 * adapt * rgb_to_xyz;
        let from_lms = to_lms.inverse();
        let to_mat3 =
            |m: DMat3| Mat3::from_cols(m.x_axis.as_vec3(), m.y_axis.as_vec3(), m.z_axis.as_vec3());
        (to_mat3(to_lms), to_mat3(from_lms))
    }
}

/// Bradford chromatic adaptation matrix from `src_white` to `dst_white` in CIE XYZ.
pub fn bradford_adaptation_matrix(src_white: Chromaticity, dst_white: Chromaticity) -> DMat3 {
    if src_white.approx_eq(&dst_white, 1e-6) {
        return DMat3::IDENTITY;
    }

    // Standard Bradford cone response matrix (row-major converted to glam column-major).
    let m_bfd = DMat3::from_cols(
        DVec3::new(0.8951000, -0.7502000, 0.0389000),
        DVec3::new(0.2664000, 1.7135000, -0.0685000),
        DVec3::new(-0.1614000, 0.0367000, 1.0296000),
    );
    let m_bfd_inv = m_bfd.inverse();

    let src_cone = m_bfd * src_white.to_xyz();
    let dst_cone = m_bfd * dst_white.to_xyz();

    if src_cone.x.abs() < 1e-9 || src_cone.y.abs() < 1e-9 || src_cone.z.abs() < 1e-9 {
        return DMat3::IDENTITY;
    }

    let scale = DMat3::from_diagonal(DVec3::new(
        dst_cone.x / src_cone.x,
        dst_cone.y / src_cone.y,
        dst_cone.z / src_cone.z,
    ));

    m_bfd_inv * scale * m_bfd
}

/// Computes the 3×3 linear RGB (`src`) → linear RGB (`dst`) conversion matrix.
///
/// Uses `f64` internally and returns exact `Mat3::IDENTITY` when primaries already match.
pub fn rgb_to_rgb_matrix(src: Primaries, dst: Primaries, adapt_white: bool) -> Mat3 {
    if src.approx_eq(&dst, 1e-6) {
        return Mat3::IDENTITY;
    }

    let Some(src_to_xyz) = src.rgb_to_xyz() else {
        return Mat3::IDENTITY;
    };
    let Some(dst_to_xyz) = dst.rgb_to_xyz() else {
        return Mat3::IDENTITY;
    };

    let adapt = if adapt_white {
        bradford_adaptation_matrix(src.w, dst.w)
    } else {
        DMat3::IDENTITY
    };

    let m = dst_to_xyz.inverse() * adapt * src_to_xyz;
    Mat3::from_cols(m.x_axis.as_vec3(), m.y_axis.as_vec3(), m.z_axis.as_vec3())
}

// --- Reference EOTF / OETF & Tone Mapping (f64) ---

const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;
pub const PQ_MAX_NITS: f64 = 10000.0;

/// SMPTE ST 2084 PQ EOTF: electrical `[0, 1]` → absolute optical luminance in cd/m² `[0, 10000]`.
#[inline]
pub fn pq_eotf(e: f64) -> f64 {
    let e = e.clamp(0.0, 1.0);
    if e <= 0.0 {
        return 0.0;
    }
    let ep = e.powf(1.0 / PQ_M2);
    let num = (ep - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * ep).max(1e-12);
    (num / den).powf(1.0 / PQ_M1) * PQ_MAX_NITS
}

/// SMPTE ST 2084 PQ inverse EOTF (OETF): absolute optical luminance in cd/m² `[0, 10000]` →
/// electrical `[0, 1]`.
#[inline]
pub fn pq_oetf(nits: f64) -> f64 {
    let y = (nits / PQ_MAX_NITS).clamp(0.0, 1.0);
    if y <= 0.0 {
        return 0.0;
    }
    let yp = y.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * yp) / (1.0 + PQ_C3 * yp)).powf(PQ_M2)
}

/// IEC 61966-2-1 two-piece sRGB EOTF (compound_power_2_4).
#[inline]
pub fn srgb_eotf(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 two-piece sRGB OETF (inverse of `srgb_eotf`).
#[inline]
pub fn srgb_oetf(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Pure gamma 2.2 EOTF.
#[inline]
pub fn gamma22_eotf(v: f64) -> f64 {
    v.clamp(0.0, 1.0).powf(2.2)
}

/// Pure gamma 2.2 OETF.
#[inline]
pub fn gamma22_oetf(v: f64) -> f64 {
    v.clamp(0.0, 1.0).powf(1.0 / 2.2)
}

/// ITU-R BT.2390-11 Section 5.4.1 EETF (Hermite spline in PQ space).
///
/// Maps optical luminance `l_nits` from `[src_min, src_max]` to `[dst_min, dst_max]`.
/// Strictly identity below the knee `KS = 1.5 * max_lum - 0.5`, and preserves pure black
/// `0.0` with zero lift when `dst_min == 0.0` (OLED).
pub fn bt2390_eetf(l_nits: f64, src_min: f64, src_max: f64, dst_min: f64, dst_max: f64) -> f64 {
    if l_nits <= 0.0 {
        return dst_min.max(0.0);
    }
    if src_max <= dst_max * 1.001 {
        return l_nits.clamp(dst_min, dst_max);
    }

    let pq_src_min = pq_oetf(src_min.max(0.0));
    let pq_src_max = pq_oetf(src_max.max(src_min + 1.0));
    let span = (pq_src_max - pq_src_min).max(1e-6);

    let pq_dst_min = pq_oetf(dst_min.max(0.0));
    let pq_dst_max = pq_oetf(dst_max.max(dst_min + 1.0));

    let e1 = ((pq_oetf(l_nits) - pq_src_min) / span).clamp(0.0, 1.0);
    let min_lum = ((pq_dst_min - pq_src_min) / span).max(0.0);
    let max_lum = ((pq_dst_max - pq_src_min) / span).clamp(1e-4, 1.0);

    let ks = (1.5 * max_lum - 0.5).clamp(0.0, max_lum);

    let e2 = if e1 < ks {
        e1
    } else {
        let denom = (1.0 - ks).max(1e-6);
        let t = ((e1 - ks) / denom).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        (2.0 * t3 - 3.0 * t2 + 1.0) * ks
            + (t3 - 2.0 * t2 + t) * (1.0 - ks)
            + (-2.0 * t3 + 3.0 * t2) * max_lum
    };

    let e3 = if min_lum > 0.0 {
        let omt = 1.0 - e2;
        e2 + min_lum * omt * omt * omt * omt
    } else {
        e2
    };

    let pq_out = (e3 * span + pq_src_min).clamp(0.0, 1.0);
    pq_eotf(pq_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_to_xyz_matches_spec() {
        let m = Primaries::SRGB.rgb_to_xyz().unwrap();
        // Known IEC 61966-2-1 white column sum = D65 XYZ (0.9504559, 1.0, 1.0890577).
        let white = m * DVec3::ONE;
        assert!((white.x - 0.950456).abs() < 1e-4, "white={white:?}");
        assert!((white.y - 1.0).abs() < 1e-6, "white={white:?}");
        assert!((white.z - 1.089058).abs() < 1e-4, "white={white:?}");
    }

    #[test]
    fn primaries_roundtrip_matrices() {
        let srgb_to_2020 = rgb_to_rgb_matrix(Primaries::SRGB, Primaries::BT2020, true);
        let bt2020_to_srgb = rgb_to_rgb_matrix(Primaries::BT2020, Primaries::SRGB, true);
        let prod = bt2020_to_srgb * srgb_to_2020;
        for c in 0..3 {
            for r in 0..3 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (prod.col(c)[r] - expected).abs() < 1e-5,
                    "mismatch at ({r},{c}): {}",
                    prod.col(c)[r]
                );
            }
        }
        // White point (1,1,1) maps to (1,1,1)
        let w = srgb_to_2020 * Vec3::ONE;
        assert!((w - Vec3::ONE).length() < 1e-5, "w={w:?}");
    }

    #[test]
    fn bradford_dci_p3_to_d65_white_preserved() {
        let m = rgb_to_rgb_matrix(Primaries::DCI_P3, Primaries::BT2020, true);
        let w = m * Vec3::ONE;
        assert!((w - Vec3::ONE).length() < 1e-5, "w={w:?}");
    }

    #[test]
    fn pq_roundtrip_precision() {
        for &nits in &[
            0.0, 0.005, 0.1, 1.0, 18.0, 100.0, 203.0, 400.0, 1000.0, 4000.0, 10000.0,
        ] {
            let e = pq_oetf(nits);
            let back = pq_eotf(e);
            assert!(
                (back - nits).abs() < 1e-6_f64.max(nits * 1e-6),
                "nits={nits}, e={e}, back={back}"
            );
        }
    }

    #[test]
    fn bt2390_identity_below_knee_and_pure_black_oled() {
        // 4000-nit content on 1000-nit OLED (dst_min = 0.0):
        // KS ≈ 0.7494 -> ~475 nits; everything below 450 nits must be strictly untouched!
        assert_eq!(bt2390_eetf(0.0, 0.0, 4000.0, 0.0, 1000.0), 0.0);
        for &nits in &[0.005, 1.0, 50.0, 100.0, 203.0, 400.0] {
            let mapped = bt2390_eetf(nits, 0.0, 4000.0, 0.0, 1000.0);
            assert!(
                (mapped - nits).abs() < 1e-3,
                "expected identity below knee: nits={nits}, mapped={mapped}"
            );
        }
        // Monotonic up to dst_max = 1000 nits.
        let mut prev = 0.0;
        for step in 1..=100 {
            let l = (step as f64 / 100.0) * 4000.0;
            let mapped = bt2390_eetf(l, 0.0, 4000.0, 0.0, 1000.0);
            assert!(
                mapped >= prev - 1e-6,
                "non-monotonic at {l}: {mapped} < {prev}"
            );
            assert!(mapped <= 1000.0 + 1e-3, "exceeded peak at {l}: {mapped}");
            prev = mapped;
        }
        let peak = bt2390_eetf(4000.0, 0.0, 4000.0, 0.0, 1000.0);
        assert!((peak - 1000.0).abs() < 0.5, "peak={peak}");
    }
}
