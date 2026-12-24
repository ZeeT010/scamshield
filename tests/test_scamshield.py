import pandas as pd
import pytest

from scamshield.baseline import best_threshold, score
from scamshield.data import TABLE, drop_near_copies, normalise


def test_links_and_numbers_look_the_same_in_every_dataset():
    assert normalise("Call <PHONE_NUMBER>") == normalise("call +91-9988776655")
    assert normalise("Go to https://a.b/c now") == normalise("go to sbi-kyc.com now")


def test_hindi_text_survives():
    assert normalise("आपका खाता ब्लॉक है") == "आपका खाता ब्लॉक है"


def test_a_test_message_wins_over_its_copy_in_training():
    d = pd.DataFrame({"text": ["Your parcel 123 is held, pay now", "Your parcel 999 is held, pay now", "see you at lunch"],
                      "split": ["train", "test", "train"]})
    out = drop_near_copies(d)
    assert sorted(out.split) == ["test", "train"] and len(out) == 2


def test_score_and_threshold():
    s = score([1, 1, 0, 0], [1, 0, 1, 0])
    assert (s["precision"], s["recall"], s["false_alarm_rate"]) == (0.5, 0.5, 0.5)
    assert best_threshold([0, 0, 1, 1], [.1, .2, .7, .9]) == 0.7


@pytest.mark.skipif(not TABLE.exists(), reason="run scamshield.data first")
def test_no_message_is_shared_between_splits():
    d = pd.read_csv(TABLE)
    assert not d.text.map(normalise).duplicated().any()
    assert set(d.label) == {0, 1}
