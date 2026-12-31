//! What a load takes of the GPU beside the text model's own layers.
//!
//! Sizing (`fit`) hands the text model what is left once everything else has
//! its room, and the load's own measures (`inference::measured_fit`) keep the
//! same room free. `run` and `serve` each added these figures up by hand, in
//! several places; here they are named once and summed in one place, which is
//! also where a new claim on the VRAM goes.

use std::path::Path;

use crate::fit::GgufInfo;

/// The VRAM spoken for before the text model is sized, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramClaims {
    /// Other models' memory the free VRAM does not show as used yet: the
    /// embedding and decision companions, and the contexts resident models
    /// make per request.
    pub companions: u64,
    /// The projector, `0` when it goes to RAM, or where sizing places it
    /// itself (`fit::plan_offload`).
    pub projector: u64,
    /// The MTP head `--mtp` drafts with (see [`MtpHead::reserve_bytes`]).
    pub mtp_head: u64,
    /// What a micro-batch above the default adds to the compute buffer
    /// (`fit::ubatch_reserve_bytes`): an estimate, which a load that measures
    /// its own context leaves out.
    pub micro_batch: u64,
}

impl VramClaims {
    /// What stays free beside the text model and its context, for a load that
    /// measures them.
    pub fn beside_the_model(&self) -> u64 {
        self.companions
            .saturating_add(self.projector)
            .saturating_add(self.mtp_head)
    }

    /// What is taken out of the free VRAM before the text model is sized.
    pub fn total(&self) -> u64 {
        self.beside_the_model().saturating_add(self.micro_batch)
    }
}

/// The MTP head a load will draft with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpHead<'a> {
    /// No drafts.
    None,
    /// The one in the model's own GGUF, when it has one.
    BuiltIn,
    /// `--mtp-model`: a GGUF of its own.
    File(&'a Path),
}

impl<'a> MtpHead<'a> {
    /// The head of a load with `--mtp mtp` and `--mtp-model file`. It drafts
    /// only on the scheduler's one slot, and never for a model loaded with
    /// its projector.
    pub fn of(mtp: u32, file: Option<&'a Path>, batch_size: usize, projector: bool) -> Self {
        if mtp == 0 || batch_size != 1 || projector {
            return Self::None;
        }
        file.map_or(Self::BuiltIn, Self::File)
    }

    /// The VRAM it takes beside the model: its context, and its file when it
    /// has one of its own. The experts of a head in the model's GGUF are the
    /// expert cache's plan to place (`fit::plan_moe_cache`).
    pub fn reserve_bytes(
        self,
        info: Option<&GgufInfo>,
        ctx_size: u32,
        kv_bytes_per_elem_k: f64,
        kv_bytes_per_elem_v: f64,
        n_ubatch: u32,
    ) -> u64 {
        match self {
            Self::None => 0,
            Self::BuiltIn => crate::fit::mtp_reserve_bytes(
                info,
                ctx_size,
                kv_bytes_per_elem_k,
                kv_bytes_per_elem_v,
                n_ubatch,
            ),
            Self::File(file) => crate::fit::mtp_file_reserve_bytes(
                std::fs::metadata(file).map_or(0, |m| m.len()),
                info,
                ctx_size,
                kv_bytes_per_elem_k,
                kv_bytes_per_elem_v,
                n_ubatch,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_claims_add_up_with_and_without_the_micro_batch() {
        let claims = VramClaims {
            companions: 1,
            projector: 10,
            mtp_head: 100,
            micro_batch: 1000,
        };
        assert_eq!(claims.beside_the_model(), 111);
        assert_eq!(claims.total(), 1111);
        assert_eq!(VramClaims::default().total(), 0);
        let full = VramClaims {
            companions: u64::MAX,
            ..claims
        };
        assert_eq!(full.total(), u64::MAX);
    }

    /// A head is reserved for only where it will draft, and the file named
    /// with `--mtp-model` wins over the model's own head.
    #[test]
    fn a_head_is_counted_only_where_it_drafts() {
        let file = Path::new("head.gguf");
        assert_eq!(MtpHead::of(2, None, 1, false), MtpHead::BuiltIn);
        assert_eq!(MtpHead::of(2, Some(file), 1, false), MtpHead::File(file));
        assert_eq!(MtpHead::of(0, Some(file), 1, false), MtpHead::None);
        assert_eq!(MtpHead::of(2, Some(file), 4, false), MtpHead::None);
        assert_eq!(MtpHead::of(2, None, 1, true), MtpHead::None);
        assert_eq!(MtpHead::None.reserve_bytes(None, 4096, 2.0, 2.0, 512), 0);
    }

    /// `serve` counted nothing for `--mtp-model`: the file is charged whole.
    #[test]
    fn a_head_in_its_own_file_is_charged_its_size() {
        let path = std::env::temp_dir().join(format!("eullm-head-{}.gguf", std::process::id()));
        std::fs::write(&path, vec![0u8; 5000]).unwrap();
        let charged = MtpHead::File(&path).reserve_bytes(None, 4096, 2.0, 2.0, 512);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(charged, 5000);
    }
}
