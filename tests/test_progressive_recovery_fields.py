import pytest

from app.ai.providers.openai.progressive_fields import ProgressiveFieldError, ProgressiveFields


# 빈 값의 키를 알 수 있는 경우 그 항목만 실패로 남기고 뒤따르는 정상 필드를 전달하는지 확인한다.
def test_identifiable_blank_is_a_hole_and_later_valid_fields_survive():
    parser = ProgressiveFields(["s0", "s1", "s2"], recover_holes=True)

    # 중간 값이 공백인 입력을 흘린 뒤 정상 필드와 누락 분류를 대조하고 최종 객체로 다시 확인한다.
    assert parser.feed('{"s0":"앞","s1":" ","s2":"뒤"}') == [("s0", "앞"), ("s2", "뒤")]
    assert parser.drain_failures() == [("s1", "PROGRESSIVE_VALUE_BLANK")]
    parser.complete({"s0": "앞", "s1": " ", "s2": "뒤"})


# 기대 순서를 건너뛴 키를 알 수 있으면 일시적인 누락으로 분류하고 다음 정상 값을 보존하는지 검증한다.
def test_known_monotonic_missing_key_is_distinct_from_wrong_or_duplicate_key():
    parser = ProgressiveFields(["s0", "s1", "s2"], recover_holes=True)

    # 확정 가능한 키가 순서대로 도착한 뒤에 생략된 중간 키의 오류를 별도로 꺼낸다.
    assert parser.feed('{"s0":"앞","s2":"뒤"}') == [("s0", "앞"), ("s2", "뒤")]
    assert parser.drain_failures() == [("s1", "PROGRESSIVE_KEY_MISSING")]
    parser.complete({"s0": "앞", "s2": "뒤"})


# 키 중복이나 잘못된 값·경계에서는 전체 해석을 중단하고, 같은 델타에서 이미 닫힌 정상 값만 회수하는지 확인한다.
@pytest.mark.parametrize("tail", ['"s0":"중복"}', '"s9":"임의"}', '"s1":42}', '"s1":"뒤"x'])
def test_unsafe_boundary_stops_but_closed_prefix_in_same_delta_is_retained(tail):
    parser = ProgressiveFields(["s0", "s1"], recover_holes=True)

    # 첫 값 뒤에 네 종류의 잘못된 경계를 붙여 실패와 회수 가능 범위를 함께 확인한다.
    with pytest.raises(ProgressiveFieldError):
        parser.feed('{"s0":"앞",' + tail)
    assert parser.drain_salvage() == [("s0", "앞")]


# 정상적으로 닫힌 객체가 빠뜨린 뒷 키는 식별하고, 닫히지 않은 문자열은 최종 객체 후보가 있어도 확정할 수 없는지 비교한다.
def test_final_missing_tail_is_identified_but_partial_string_is_never_guessed():
    parser = ProgressiveFields(["s0", "s1", "s2"], recover_holes=True)

    # 닫힌 응답을 먼저 검사해 누락된 키와 그 순서를 확정할 수 있는지 확인한다.
    assert parser.feed('{"s0":"앞"}') == [("s0", "앞")]
    assert parser.drain_failures() == [
        ("s1", "PROGRESSIVE_KEY_MISSING"),
        ("s2", "PROGRESSIVE_KEY_MISSING"),
    ]
    parser.complete({"s0": "앞"})

    # 같은 입력 경계에서 문자열 자체가 끝나지 않으면, 최종 값처럼 보이는 후보도 기존 상태를 덮어쓰지 못하게 한다.
    interrupted = ProgressiveFields(["s0", "s1"], recover_holes=True)
    assert interrupted.feed('{"s0":"앞","s1":"미완') == [("s0", "앞")]
    with pytest.raises(ProgressiveFieldError):
        interrupted.complete({"s0": "앞", "s1": "미완"})
