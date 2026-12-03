"""Logit-adjusted knowledge distillation losses for TVAC students."""

import torch
import torch.nn.functional as F


def distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    log_prior: torch.Tensor,
    *,
    alpha: float = 0.6,
    temperature: float = 2.5,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """Combined logit-adjusted CE + temperature-scaled KL distillation loss.

    Supports mixed batches containing both labelled tracks (`labels >= 0`) and
    unlabelled tracks (`labels < 0`). Labelled tracks combine ground-truth
    logit-adjusted cross-entropy with soft KL distillation from the teacher;
    unlabelled tracks receive pure soft KL distillation.

    Both `student_logits` and `teacher_logits` are expected in the same
    class-balanced (logit-adjusted) space, matching TVAC's `LogitAdjustedLoss`.

    Args:
        student_logits: Raw student logits `(B, C)`.
        teacher_logits: Cached teacher logits `(B, C)`.
        labels: Integer class labels `(B,)`; `< 0` marks unlabelled tracks.
        log_prior: Log class prior `(C,)` used in logit-adjusted CE.
        alpha: Weight on the KL distillation term for labelled tracks in [0, 1].
        temperature: Softmax temperature `T > 0` for KL distillation.
        label_smoothing: Uniform label smoothing for labelled CE.

    Returns:
        Scalar mean loss over the batch.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    s_logp = F.log_softmax(student_logits / temperature, dim=-1)
    t_prob = F.softmax(teacher_logits.detach().float() / temperature, dim=-1)
    kl_per_item = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * (
        temperature**2
    )

    labelled = labels >= 0
    if not labelled.any():
        return kl_per_item.mean()

    ce_labelled = F.cross_entropy(
        student_logits[labelled] + log_prior.to(student_logits.device),
        labels[labelled],
        label_smoothing=label_smoothing,
        reduction="none",
    )
    loss_per_item = kl_per_item.clone()
    loss_per_item[labelled] = (1.0 - alpha) * ce_labelled + alpha * kl_per_item[
        labelled
    ]
    return loss_per_item.mean()


def feature_hint_loss(
    student_emb: torch.Tensor, teacher_emb: torch.Tensor
) -> torch.Tensor:
    """Cosine distance loss between normalised student/teacher embeddings."""
    s = F.normalize(student_emb.float(), dim=-1)
    t = F.normalize(teacher_emb.detach().float(), dim=-1)
    return (1.0 - (s * t).sum(dim=-1)).mean()
