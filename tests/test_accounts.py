from tools.accounts import get_account

def test_known_customer():
    assert get_account("LN-24018")["emi_amount"] > 0

def test_unknown_customer():
    assert get_account("NOPE")["error"] == "loan_not_found"