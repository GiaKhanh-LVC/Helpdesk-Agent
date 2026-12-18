import re
from src.core.contracts import ChatResponse, RouteType


def handoff():
    return ChatResponse(route=RouteType.HANDOFF, reply="Cần nhân viên hỗ trợ xác minh thêm.")


def canonical(sentence):
    sentence = " ".join(sentence.casefold().split()).rstrip(".")
    for variant, standard in (("miễn phí giao hàng", "miễn phí vận chuyển"),
                              ("lệ phí vận chuyển", "phí vận chuyển"),
                              ("chi phí vận chuyển", "phí vận chuyển")):
        sentence = re.sub(r"\b" + variant + r"\b", standard, sentence)
    return sentence


def review_policy(text, chunks):
    evidence = {chunk.doc_id: chunk.content for chunk in chunks}
    citations = []
    for line in text.strip().splitlines():
        match = re.fullmatch(r"(.+?)\s+\[(doc#\d+)\]", line.strip())
        if not match:
            return handoff()
        claim, doc = match.groups()
        if doc not in evidence or canonical(claim) != canonical(evidence[doc]):
            return handoff()
        citations.append(doc)
    if not citations:
        return handoff()
    return ChatResponse(route=RouteType.POLICY, reply=text, citations=list(dict.fromkeys(citations)))


def review_tool(result, checkpoint=None):
    if result.requires_hitl:
        if not checkpoint or checkpoint.status != "pending":
            return handoff()
        return ChatResponse(route=RouteType.ORDER_RETURN, reply="Yêu cầu đang chờ nhân viên duyệt.",
                            tool_status="pending", hitl_checkpoint_id=checkpoint.checkpoint_id)
    if not result.ok:
        return ChatResponse(route=RouteType.ORDER_RETURN, reply="Công cụ chưa thực hiện được yêu cầu.",
                            tool_status="failed")
    return ChatResponse(route=RouteType.ORDER_RETURN, reply=str(result.data), tool_status="success")
