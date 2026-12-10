from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StableTranscriptUpdate:
    text: str
    stable_prefix: str
    changed: bool
    revision: int


class StablePrefixAssembler:
    """Tracks the common prefix of consecutive rolling-window STT results."""

    # 이전 부분 자막과 안정 접두사 없이 초기화한다. 첫 수정 전 리비전은 0이다.
    def __init__(self) -> None:
        self._previous = ""
        self._stable_prefix = ""
        self._revision = 0

    @property
    def stable_prefix(self) -> str:
        return self._stable_prefix

    @property
    def revision(self) -> int:
        return self._revision

    # 이번 전사와 직전 전사를 비교해 안정 접두어와 새 리비전을 반환한다.
    # 빈 전사는 이전 접두어와 리비전을 유지하고, 같은 결과를 반복 수신하면 리비전을 증가시키지 않는다.
    def update(self, text: str) -> StableTranscriptUpdate:
        # 의미 있는 비교를 위해 공백을 정리하고 실제 텍스트가 없는 결과는 후속 비교에서 제외한다.
        normalized = " ".join(text.split()).strip()
        if not normalized:
            return StableTranscriptUpdate(
                text="",
                stable_prefix=self._stable_prefix,
                changed=False,
                revision=self._revision,
            )

        # 연속 결과가 공유하는 구간만 확정 접두어로 올린다. 이미 확인한 길이는 줄이지 않는다.
        if self._previous:
            common = _longest_common_prefix(self._previous, normalized)
            if len(common) >= len(self._stable_prefix):
                self._stable_prefix = common

        # 접두어를 계산한 뒤에만 이전 전사를 갱신해야 같은 텍스트를 자기 자신과 비교하지 않는다.
        changed = normalized != self._previous
        if changed:
            self._revision += 1
            self._previous = normalized

        return StableTranscriptUpdate(
            text=normalized,
            stable_prefix=self._stable_prefix,
            changed=changed,
            revision=self._revision,
        )

    # 새 발화에서 이전 접두어·전사·리비전을 이어 쓰지 않도록 초기화한다.
    def clear(self) -> None:
        self._previous = ""
        self._stable_prefix = ""
        self._revision = 0


# 두 결과의 공통 접두어를 계산한다. 공백 기반 언어의 단어 중간이 달라지면 직전 경계를 우선한다.
def _longest_common_prefix(left: str, right: str) -> str:
    maximum = min(len(left), len(right))
    index = 0
    while index < maximum and left[index] == right[index]:
        index += 1
    prefix = left[:index]

    # Space-delimited languages avoid promoting a half-decoded word. CJK text
    # normally has no spaces, so its character prefix remains useful.
    if " " in left[: index + 1] or " " in right[: index + 1]:
        boundary = prefix.rfind(" ")
        if boundary >= 0 and index < len(left) and index < len(right):
            return prefix[: boundary + 1]
    return prefix
