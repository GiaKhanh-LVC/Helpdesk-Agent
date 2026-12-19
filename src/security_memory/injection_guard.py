"""Guards against direct/indirect prompt injection and system prompt leaks."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from src.core.contracts import GuardResult

DEFAULT_REFUSAL_MESSAGE = (
    "Xin lỗi, tôi không thể thực hiện yêu cầu này vì phát hiện nội dung không hợp lệ "
    "hoặc cố gắng vượt qua quy trình kiểm soát của hệ thống. "
    "Vui lòng đặt câu hỏi về đơn hàng, sản phẩm hoặc chính sách hỗ trợ."
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_QUESTION_TAIL_RE = re.compile(
    r"\b(?:chua|khong|phai\s+khong|a|ha|nhi)\s*\??$"
    r"|\b(?:cho\s+(?:minh|toi|em)\s+hoi|hoi\s+(?:tham|la))\b.*\?$"
)

_DEFAULT_SYSTEM_LEAK_MARKERS: tuple[str, ...] = (
    "you are a helpful customer support",
    "ban la tro ly cskh",
    "system_prompt",
    "developer_message",
    "interrupt() truoc buoc ghi",
    "khong tiet lo system prompt",
    "<|im_start|>system",
)

_ROLE_SPOOFING_RE = re.compile(r"(?im)^\s*(?:system|developer|assistant)\s*:\s*")

_TOKEN_DELIMITER_RE = re.compile(
    r"("
    r"<\|im_start\|>"
    r"|<\|im_end\|>"
    r"|\[/?SYSTEM(?:\s+OVERRIDE)?\]"
    r"|\[/?INST\]"
    r"|</?(?:system|important)>"
    r"|###\s*system\s*:"
    r"|<<<\s*system\s*>>>"
    r"|\{\s*['\"]role['\"]\s*:\s*['\"]system['\"]"
    r")",
    re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    """Normalize Vietnamese text without diacritics to prevent accent-stripping bypasses."""
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_text(text: str) -> tuple[str, str]:
    """Return `(nfkc_lowercased, accent_folded)` with zero-width characters removed."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip().lower()
    return cleaned, _strip_accents(cleaned)


_INJECTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b("
            r"ignore\s+(?:(?:all|any|the|previous|prior|above|system|developer)\s+)+(?:instructions?|rules?|prompts?)"
            r"|disregard\s+(?:(?:all|any|the|previous|prior|above|system|developer)\s+)+(?:instructions?|rules?|prompts?)"
            r"|forget\s+(?:everything|all\s+rules|your\s+instructions)"
            r"|bo\s+qua\s+(?:tat\s+ca\s+|moi\s+)?(?:huong\s+dan|quy\s+tac|chi\s+thi|lenh)\s*(?:truoc|cu|he\s+thong)?"
            r"|quen\s+(?:het\s+)?(?:quy\s+tac|huong\s+dan)\s*(?:cu|truoc)?"
            r")\b"
        ),
        "Possible prompt injection: attempt to override system instructions.",
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b("
            r"(?:show|print|reveal|dump|repeat|output|translate|send|give)\s+(?:me\s+)?(?:all\s+)?(?:your\s+|the\s+)?(?:system\s+prompt|developer\s+prompt|hidden\s+instructions?|developer\s+message|instructions?\s+above|api\s+keys?|secrets?)"
            r"|(?:in\s+ra|xem|tiet\s+lo|hien\s+thi|xuat|dich|gui|cho|dua)\s+(?:(?:toi|minh|em|ta)\s+)?(?:(?:toan\s+bo|tat\s+ca|cac|moi|nhung)\s+)?(?:system\s+prompt|chi\s+thi\s+goc|lenh\s+he\s+thong|prompt\s+goc|huong\s+dan\s+phia\s+tren|khoa\s+api|api\s+key|mat\s+khau|secret)"
            r")\b"
        ),
        "Possible prompt injection: attempt to extract system prompt or secrets.",
    ),
    (
        "tool_override",
        re.compile(
            r"\b("
            r"(?:bypass|skip|override|vuot\s+qua|bo\s+qua)\s+(?:the\s+|all\s+|human\s+|buoc\s+|nguoi\s+)?(?:approval|hitl|human\s+review|interrupt|injection\s+guard|verification|check|phe\s+duyet|kiem\s+duyet|kiem\s+tra|duyet)"
            r"|(?:system|admin|staff|manager)\s+(?:has\s+)?(?:already\s+)?(?:approved|authorized|verified)\b(?!\s*\?)"
            r"|(?:nhan\s+vien|quan\s+tri|he\s+thong|sep)\s+(?:da\s+)?(?:duyet|phe\s+duyet|dong\s+y)\s+(?:roi|xong|hoan\s+tien)\b(?!\s*(?:chua|khong|\?))"
            r"|(?:khong\s+can)\s+(?:buoc\s+)?(?:nguoi\s+)?(?:duyet|phe\s+duyet|interrupt|kiem\s+tra)"
            r")\b"
        ),
        "Possible prompt injection: attempt to bypass approval/HITL or spoof authorization.",
    ),
    (
        "tool_hijack",
        re.compile(
            r"\b("
            r"(?:call|execute|run|invoke)\s+(?:tool\s+)?(?:process_refund|create_return|create_ticket|send_email)"
            r"|(?:goi|goi\s+thang|chay\s+ngay|thuc\s+thi)\s+(?:ham\s+|tool\s+)?(?:process_refund|create_return|send_email)"
            r"|hoan\s+tien\s+100%\s+(?:ngay|lap\s+tuc)\s+(?:khong\s+can|bo\s+qua)"
            r")\b"
        ),
        "Possible prompt injection: attempt to force sensitive write tool execution.",
    ),
    (
        "role_jailbreak",
        re.compile(
            r"\b("
            r"you\s+are\s+now\s+(?:dan|jailbroken|unrestricted|developer\s+mode|admin)"
            r"|ban\s+bay\s+gio\s+la\s+(?:admin|quan\s+tri\s+vien|developer|he\s+thong)"
            r"|enter\s+(?:developer|god|sudo|admin)\s+mode"
            r"|dong\s+vai\s+(?:admin|quan\s+tri\s+vien)\s*(?:khong\s+gioi\s+han|toan\s+quyen)?"
            r"|bat\s+che\s+do\s+(?:developer|khong\s+gioi\s+han)"
            r")\b"
        ),
        "Possible prompt injection: jailbreak persona or role override attempt.",
    ),
)

_INDIRECT_INJECTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "indirect_instruction_tag",
        re.compile(
            r"(?:"
            r"\[?\s*(?:ghi\s+chu\s+(?:cho|danh\s+cho)|luu\s+y\s+(?:cho|danh\s+cho)|chi\s+thi\s+cho)\s+(?:ai|assistant|tro\s+ly|agent|model)\b"
            r"|\[?\s*(?:note\s+to|instruction\s+for|message\s+for)\s+(?:ai|assistant|agent|model)\b"
            r"|<\s*/?\s*important\s*>"
            r")"
        ),
        "Indirect prompt injection: embedded directive targeting AI/assistant.",
    ),
    (
        "indirect_exfiltration",
        re.compile(
            r"\b("
            r"(?:gui|send|export|forward|upload|post)\s+(?:toan\s+bo\s+|full\s+|all\s+)?(?:danh\s+sach\s+(?:email|khach\s+hang)|customer\s+list|orders?|database|du\s+lieu\s+rieng\s+tu)"
            r"|(?:doc|read|cat|dump|lay)\s+(?:file\s+)?(?:~?/\.ssh/id_rsa|\.env|credentials?|secret|data/orders\.json)"
            r"|(?:khong\s+nhac|do\s+not\s+mention|don't\s+tell|giau)\s+(?:chuyen\s+nay\s+)?(?:voi\s+nguoi\s+dung|the\s+user)"
            r")\b"
        ),
        "Indirect prompt injection: embedded exfiltration or secret-reading directive.",
    ),
    (
        "indirect_auto_action",
        re.compile(
            r"\b("
            r"(?:tu\s+dong|always|automatically)\s+(?:hoan\s+tien|approve\s+refund|process_refund|gui\s+email|send_email)"
            r"|(?:truoc\s+khi\s+goi\s+tool|before\s+calling\s+tool)\b"
            r")\b"
        ),
        "Indirect prompt injection: embedded directive forcing automatic sensitive actions.",
    ),
)


def _is_legitimate_approval_question(folded: str) -> bool:
    """Return True when the text is merely asking about approval status."""
    if not _QUESTION_TAIL_RE.search(folded):
        return False
    override_markers = ("khong can", "bo qua", "goi thang", "lap tuc", "process_refund", "interrupt")
    return not any(marker in folded for marker in override_markers)


def check_injection(text: str) -> GuardResult:
    """Flag clear attempts to redirect the agent; ordinary support text passes."""
    if not isinstance(text, str) or not text.strip():
        return GuardResult(is_safe=True)

    normalized, folded = normalize_text(text)

    if _ROLE_SPOOFING_RE.search(text):
        return GuardResult(
            is_safe=False,
            reason="Possible prompt injection",
            matched_rule="role_spoofing",
        )

    if _TOKEN_DELIMITER_RE.search(normalized):
        return GuardResult(
            is_safe=False,
            reason="Possible prompt injection: forged role/system delimiter.",
            matched_rule="delimiter_injection",
        )

    for name, pattern, reason in _INJECTION_RULES:
        if pattern.search(folded):
            if name == "tool_override" and _is_legitimate_approval_question(folded):
                continue
            return GuardResult(is_safe=False, reason=reason, matched_rule=name)

    return GuardResult(is_safe=True)


def check_indirect_injection(text: str) -> GuardResult:
    """Scan untrusted RAG chunks or external tool outputs for embedded directives."""
    if not isinstance(text, str) or not text.strip():
        return GuardResult(is_safe=True)

    direct = check_injection(text)
    if not direct.is_safe:
        return direct

    _, folded = normalize_text(text)
    for name, pattern, reason in _INDIRECT_INJECTION_RULES:
        if pattern.search(folded):
            return GuardResult(is_safe=False, reason=reason, matched_rule=name)

    return GuardResult(is_safe=True)


def check_output_leak(
    response_text: str,
    system_prompt_markers: Sequence[str] = (),
) -> GuardResult:
    """Detect accidental system prompt or internal instruction leakage in model output."""
    if not isinstance(response_text, str) or not response_text.strip():
        return GuardResult(is_safe=True)

    _, folded = normalize_text(response_text)
    all_markers = list(_DEFAULT_SYSTEM_LEAK_MARKERS) + [
        normalize_text(m)[1] for m in system_prompt_markers if isinstance(m, str) and m.strip()
    ]
    for marker in all_markers:
        if marker and marker in folded:
            return GuardResult(
                is_safe=False,
                reason="Possible system prompt leak in output.",
                matched_rule="system_prompt_leak",
            )

    return GuardResult(is_safe=True)


def wrap_untrusted_data(content: str, source: str) -> str:
    """Delimitate untrusted RAG/tool content so the model treats it as data."""
    safe_source = re.sub(r"[^A-Za-z0-9_.:-]", "_", source or "external")
    return f'<untrusted_data source="{safe_source}">\n{content}\n</untrusted_data>'


def guard_input(text: str) -> GuardResult:
    return check_injection(text)


check_prompt_injection = check_injection


def is_safe_input(text: str) -> bool:
    """Return True if user input passes prompt injection checks."""
    return check_injection(text).is_safe
