from tickets import clean_text, build_text_model


# Test 14: Text should be lowercase and punctuation removed
def test_clean_text():
    result = clean_text(" HELLO!!! Internet   NOT Working 123 ")

    assert result == "hello internet not working 123"


# Test 15: Model should correctly learn simple ticket categories
def test_build_text_model():
    texts = [
        "payment failed bill issue",
        "wrong monthly bill amount",
        "new internet installation",
        "please install new connection",
        "internet is not working",
        "no internet connection",
        "internet speed is very slow",
        "slow browsing speed"
    ]

    labels = [
        "billing", "billing",
        "installation", "installation",
        "no_connection", "no_connection",
        "slow_speed", "slow_speed"
    ]

    model = build_text_model()
    model.fit(texts, labels)

    prediction = model.predict(["my internet is not working"])

    assert prediction[0] == "no_connection"