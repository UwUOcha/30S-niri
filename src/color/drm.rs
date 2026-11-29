use drm_ffi::drm_sys::{
    hdr_metadata_infoframe, hdr_metadata_infoframe__bindgen_ty_1,
    hdr_metadata_infoframe__bindgen_ty_2, hdr_output_metadata, hdr_output_metadata__bindgen_ty_1,
};

use super::math::{Chromaticity, Primaries};

/// CTA-861.3 HDMI Static Metadata Type 1 EOTF values.
pub const HDMI_EOTF_TRADITIONAL_GAMMA_SDR: u8 = 0;
pub const HDMI_EOTF_SMPTE_ST2084: u8 = 2;
pub const HDMI_EOTF_BT_2100_HLG: u8 = 3;

/// Quantized CTA-861.3 HDR Static Metadata Type 1 payload for DRM `HDR_OUTPUT_METADATA`.
///
/// Storing quantized wire values ensures `PartialEq` reflects actual InfoFrame changes
/// so we never churn DRM property blobs over floating-point noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HdrStaticMetadataInfo {
    pub eotf: u8,
    /// RGB display primaries in CTA-861.3 0.00002 units (`[0]=R, [1]=G, [2]=B`).
    pub display_primaries: [(u16, u16); 3],
    /// White point in CTA-861.3 0.00002 units.
    pub white_point: (u16, u16),
    /// Max display mastering luminance in 1 cd/m².
    pub max_display_mastering_luminance: u16,
    /// Min display mastering luminance in 0.0001 cd/m².
    pub min_display_mastering_luminance: u16,
    /// Max Content Light Level in 1 cd/m².
    pub max_cll: u16,
    /// Max Frame-Average Light Level in 1 cd/m².
    pub max_fall: u16,
}

fn quantize_chromaticity(c: Chromaticity) -> (u16, u16) {
    let x = (c.x.clamp(0.0, 1.0) * 50000.0).round() as u16;
    let y = (c.y.clamp(0.0, 1.0) * 50000.0).round() as u16;
    (x.min(50000), y.min(50000))
}

fn quantize_nits_u16(nits: f32) -> u16 {
    if !nits.is_finite() || nits <= 0.0 {
        0
    } else {
        nits.round().clamp(0.0, u16::MAX as f32) as u16
    }
}

fn quantize_min_nits_u16(nits: f32) -> u16 {
    if !nits.is_finite() || nits <= 0.0 {
        0
    } else {
        (nits * 10000.0).round().clamp(0.0, u16::MAX as f32) as u16
    }
}

impl HdrStaticMetadataInfo {
    pub fn pq_bt2020(
        primaries: Primaries,
        min_mastering_nits: f32,
        max_mastering_nits: f32,
        max_cll: f32,
        max_fall: f32,
    ) -> Self {
        Self {
            eotf: HDMI_EOTF_SMPTE_ST2084,
            display_primaries: [
                quantize_chromaticity(primaries.r),
                quantize_chromaticity(primaries.g),
                quantize_chromaticity(primaries.b),
            ],
            white_point: quantize_chromaticity(primaries.w),
            max_display_mastering_luminance: quantize_nits_u16(max_mastering_nits),
            min_display_mastering_luminance: quantize_min_nits_u16(min_mastering_nits),
            max_cll: quantize_nits_u16(max_cll),
            max_fall: quantize_nits_u16(max_fall),
        }
    }

    /// Brightest luminance (cd/m²) the content declares: MaxCLL, or the mastering
    /// display peak when that is higher.
    pub fn peak_nits(&self) -> f32 {
        f32::from(self.max_cll.max(self.max_display_mastering_luminance))
    }

    /// Converts into the kernel UAPI `struct hdr_output_metadata` ready for
    /// `drm::control::Device::create_property_blob`.
    pub fn to_drm_blob_struct(&self) -> hdr_output_metadata {
        // The kernel copies display_primaries into the InfoFrame as-is (no reordering in
        // drm_hdmi_infoframe_set_hdr_metadata). [R, G, B] matches KWin and gamescope.
        let infoframe = hdr_metadata_infoframe {
            eotf: self.eotf,
            metadata_type: 0, // HDMI_STATIC_METADATA_TYPE1
            display_primaries: [
                hdr_metadata_infoframe__bindgen_ty_1 {
                    x: self.display_primaries[0].0,
                    y: self.display_primaries[0].1,
                },
                hdr_metadata_infoframe__bindgen_ty_1 {
                    x: self.display_primaries[1].0,
                    y: self.display_primaries[1].1,
                },
                hdr_metadata_infoframe__bindgen_ty_1 {
                    x: self.display_primaries[2].0,
                    y: self.display_primaries[2].1,
                },
            ],
            white_point: hdr_metadata_infoframe__bindgen_ty_2 {
                x: self.white_point.0,
                y: self.white_point.1,
            },
            max_display_mastering_luminance: self.max_display_mastering_luminance,
            min_display_mastering_luminance: self.min_display_mastering_luminance,
            max_cll: self.max_cll,
            max_fall: self.max_fall,
        };

        hdr_output_metadata {
            metadata_type: 0, // HDMI_STATIC_METADATA_TYPE1
            __bindgen_anon_1: hdr_output_metadata__bindgen_ty_1 {
                hdmi_metadata_type1: infoframe,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_metadata_bt2020_abi_layout() {
        let meta =
            HdrStaticMetadataInfo::pq_bt2020(Primaries::BT2020, 0.0001, 1000.0, 1000.0, 400.0);
        let blob = meta.to_drm_blob_struct();
        assert_eq!(blob.metadata_type, 0);
        let info = unsafe { blob.__bindgen_anon_1.hdmi_metadata_type1 };
        assert_eq!(info.eotf, 2);
        assert_eq!(info.metadata_type, 0);
        // BT.2020 R=(0.708, 0.292) -> (35400, 14600)
        assert_eq!(info.display_primaries[0].x, 35400);
        assert_eq!(info.display_primaries[0].y, 14600);
        // BT.2020 G=(0.170, 0.797) -> (8500, 39850)
        assert_eq!(info.display_primaries[1].x, 8500);
        assert_eq!(info.display_primaries[1].y, 39850);
        // BT.2020 B=(0.131, 0.046) -> (6550, 2300)
        assert_eq!(info.display_primaries[2].x, 6550);
        assert_eq!(info.display_primaries[2].y, 2300);
        // D65 (0.3127, 0.3290) -> (15635, 16450)
        assert_eq!(info.white_point.x, 15635);
        assert_eq!(info.white_point.y, 16450);
        assert_eq!(info.max_display_mastering_luminance, 1000);
        assert_eq!(info.min_display_mastering_luminance, 1);
        assert_eq!(info.max_cll, 1000);
        assert_eq!(info.max_fall, 400);
    }
}
