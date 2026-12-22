//! The ExtraMetadata fields of the trailer that hold one value of a set. The names and numbers come from the
//! protobuf descriptor of `extra_info.proto` and `offset_state.proto` in Insta360 Studio 6.0.8 (`studio_worker.dll`).
//! The enums list all values that Studio knows, also the values that this library does not use. A value that Studio
//! does not know is kept as `Unknown`.

/// Makes an enum with the Studio name and number of each value, a variant `Unknown` for other numbers, and the
/// conversions from and to `u64`.
macro_rules! metadata_enum {
    (
        $(#[$meta:meta])*
        $name:ident {
            $($(#[$variant_meta:meta])* $variant:ident = $value:literal $studio:literal,)*
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $(
                #[doc = concat!("`", $studio, "` (", stringify!($value), ").")]
                $(#[$variant_meta])*
                $variant,
            )*
            /// A number that Insta360 Studio 6.0.8 does not know. Use `From<u64>` to make a value, so that a known
            /// number does not become `Unknown`.
            Unknown(u64),
        }

        impl From<u64> for $name {
            fn from(value: u64) -> Self {
                match value {
                    $($value => Self::$variant,)*
                    other => Self::Unknown(other),
                }
            }
        }

        impl From<$name> for u64 {
            fn from(value: $name) -> u64 {
                match value {
                    $($name::$variant => $value,)*
                    $name::Unknown(other) => other,
                }
            }
        }
    };
}

metadata_enum! {
    /// The recording mode (ExtraMetadata field 26 `file_group_info`, value 1, `SubMediaType`).
    SubMediaType {
        VideoNormal = 0 "VIDEO_NORMAL",
        /// The camera turns around the user on a stick, at 120 or 240 fps.
        VideoBulletTime = 1 "VIDEO_BULLETTIME",
        VideoTimelapse = 2 "VIDEO_TIMELAPSE",
        PhotoNormal = 3 "PHOTO_NORMAL",
        PhotoHdr = 4 "PHOTO_HDR",
        PhotoIntervalShooting = 5 "PHOTO_INTERVALSHOOTING",
        VideoHdr = 6 "VIDEO_HDR",
        PhotoBurst = 7 "PHOTO_BURST",
        VideoStaticTimelapse = 8 "VIDEO_STATIC_TIMELAPSE",
        /// TimeShift, the hyperlapse mode: the camera keeps only some of the captured frames.
        VideoTimeShift = 9 "VIDEO_TIMESHIFT",
        PhotoAebNightMode = 10 "PHOTO_AEB_NIGHT_MODE",
        VideoSuperNormal = 11 "VIDEO_SUPER_NORMAL",
        VideoLoopRecording = 12 "VIDEO_LOOPRECORDING",
        PhotoStarlapse = 13 "PHOTO_STARLAPSE",
        PhotoPanoMode = 14 "PHOTO_PANO_MODE",
        VideoFpv = 15 "VIDEO_FPV",
        VideoMovie = 16 "VIDEO_MOVIE",
        VideoSlowMotion = 17 "VIDEO_SLOWMOTION",
        VideoSelfie = 18 "VIDEO_SELFIE",
        PhotoPureShotPlus = 19 "PHOTO_PURESHOTPLUS",
        /// The night video mode: the camera filters this video in time. Insta360 Studio filters it with a smaller
        /// knee (see [`crate::DenoiseSettings::studio`]).
        VideoPure = 20 "VIDEO_PURE",
        VideoStarlapse = 21 "VIDEO_STARLAPSE",
        PhotoStarTrail = 22 "PHOTO_STARTRAIL",
        VideoDashCam = 23 "VIDEO_DASH_CAM",
        VideoVirPtz = 24 "VIDEO_VIR_PTZ",
        VideoOrdinary = 25 "VIDEO_ORDINARY",
        PhotoOrdinary = 26 "PHOTO_ORDINARY",
        VideoIev = 27 "VIDEO_IEV",
        PhotoAeb = 28 "PHOTO_AEB",
        LongExp = 29 "LONG_EXP",
        Photo360Pano = 30 "PHOTO_360_PANO",
        PhotoSuperPano = 31 "PHOTO_SUPER_PANO",
        PhotoGimbalPanoMode = 32 "PHOTO_GIMBAL_PANO_MODE",
        VideoConcert = 33 "VIDEO_CONCERT",
        VideoDualScene = 34 "VIDEO_DUAL_SCENE",
        PhotoPortrait = 35 "PHOTO_PORTRAIT",
        VideoPortrait = 36 "VIDEO_PORTRAIT",
    }
}

metadata_enum! {
    /// The lens guard or accessory (ExtraMetadata field 68 `offset_states`, `OffsetState`). The library stitches
    /// only [`OffsetState::Common`] and [`OffsetState::ProtectS`].
    OffsetState {
        /// No guard or accessory.
        Common = 0 "Common",
        SphereProtect = 1 "SphereProtect",
        DivingWater = 2 "DivingWater",
        DivingWater23 = 3 "DivingWater23",
        /// The standard lens guard.
        ProtectA = 4 "Protect_A",
        /// The premium lens guard.
        ProtectS = 5 "Protect_S",
        ProtectAuto = 6 "Protect_Auto",
        FilterNd16 = 7 "Filter_ND16",
        FilterNd32 = 8 "Filter_ND32",
        FilterNd64 = 9 "Filter_ND64",
        DivingWaterPro = 10 "DivingWaterPro",
        DivingAirPro = 11 "DivingAirPro",
        FilterNd128 = 12 "Filter_ND128",
        FilterJoystick = 13 "Filter_Joystick",
        G01Protect = 14 "G01Protect",
    }
}

metadata_enum! {
    /// The HDR mode of the recording (ExtraMetadata field 97 `hdr_mode_type`, `HdrModeType`).
    HdrMode {
        Unknow = 0 "HDR_MODE_UNKNOW",
        Off = 1 "HDR_MODE_OFF",
        On = 2 "HDR_MODE_ON",
    }
}

metadata_enum! {
    /// Where the HDR merge of the recording is made (ExtraMetadata field 74 `hdr_process_type`, `HdrProcessType`).
    HdrProcessType {
        External = 0 "HDR_PROCESS_EXTERNAL",
        Inner = 1 "HDR_PROCESS_INNER",
        NoHdr = 2 "NO_HDR",
        ExternalVersion2 = 3 "HDR_PROCESS_EXTERNAL_VERSION2",
    }
}

metadata_enum! {
    /// The temporal filter of the camera (ExtraMetadata field 149 `mctf_process_type`, `MCTFProcessType`). See
    /// [`crate::Trailer::studio_denoises`].
    MctfProcessType {
        Unknow = 0 "MCTF_PROCESS_TYPE_UNKNOW",
        Off = 1 "MCTF_PROCESS_TYPE_OFF",
        /// The filter of the camera chip. Insta360 Studio does not denoise these videos.
        Amba = 2 "MCTF_PROCESS_TYPE_AMBA",
        Insta = 3 "MCTF_PROCESS_TYPE_INSTA",
        PureVideo = 4 "MCTF_PROCESS_TYPE_PUREVIDEO",
        AmbaInsta = 5 "MCTF_PROCESS_TYPE_AMBA_INSTA",
        External = 6 "MCTF_PROCESS_TYPE_EXTERNAL",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_converts_to_its_value_and_back() {
        assert_eq!(SubMediaType::from(20), SubMediaType::VideoPure);
        assert_eq!(SubMediaType::from(36), SubMediaType::VideoPortrait);
        assert_eq!(OffsetState::from(5), OffsetState::ProtectS);
        assert_eq!(HdrMode::from(1), HdrMode::Off);
        assert_eq!(HdrProcessType::from(2), HdrProcessType::NoHdr);
        assert_eq!(MctfProcessType::from(2), MctfProcessType::Amba);
        for n in 0..40 {
            assert_eq!(u64::from(SubMediaType::from(n)), n);
            assert_eq!(u64::from(OffsetState::from(n)), n);
        }
        // a number that Studio does not know is kept
        assert_eq!(SubMediaType::from(1003), SubMediaType::Unknown(1003));
        assert_eq!(u64::from(MctfProcessType::from(7)), 7);
    }
}
