import pytest

from app.ai.providers.openai.progressive_fields import ProgressiveFieldError, ProgressiveFields


# 이스케이프와 필드 구분자가 델타에 나뉘어도 닫힌 문자열이 구분자를 만나기 전에는 내보내지 않는지 검증한다.
def test_split_escapes_and_closed_delimiter_only():
    parser = ProgressiveFields(["s0", "s1"])

    # 역슬래시와 뒤따르는 따옴표를 나눠 보내 필드의 종료를 오인하지 않는지 확인한다.
    assert parser.feed('{"s0":"가\\') == []
    assert parser.feed('"나"') == []
    assert parser.feed(",") == [("s0", '가"나')]
    assert parser.feed('"s1":"\ud55c') == []
    assert parser.feed('글"}') == [("s1", "한글")]

    # 직전에 나온 두 필드를 최종 본문과 같은 값으로 확정한다.
    parser.complete({"s0": '가"나', "s1": "한글"})


@pytest.mark.parametrize(
    "body",
    [
        '{"s1":"뒤","s0":"앞"}',
        '{"s0":"앞","s0":"다시"}',
        '{"s0":"앞","extra":"값"}',
        '{"s0":" "}',
        '{"s0":"앞"}',
    ],
)
def test_invalid_or_missing_fields(body):
    parser = ProgressiveFields(["s0", "s1"])
    with pytest.raises(ProgressiveFieldError):
        parser.feed(body)
        parser.complete({"s0": "앞", "s1": "뒤"})


# 점진 응답에서 이미 확정한 값과 최종 객체가 다르면 성공으로 처리하지 않는지 검증한다.
def test_late_final_mismatch_is_not_success():
    parser = ProgressiveFields(["s0"])
    assert parser.feed('{"s0":"보임"}') == [("s0", "보임")]

    # 이전에 출력한 값을 확인한 뒤, 최종 응답이 그 값을 덮어쓰려 할 때의 오류를 검사한다.
    with pytest.raises(ProgressiveFieldError, match="FINAL_MISMATCH"):
        parser.complete({"s0": "바뀜"})
