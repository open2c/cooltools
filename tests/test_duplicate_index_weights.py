import pandas as pd

from cooltools.lib.numutils import weighted_groupby_mean


def test_weighted_mean_with_repeated_row_labels():
    df = pd.DataFrame(
        {"group": ["a", "a", "b"], "value": [2, 6, 9], "weight": [1, 3, 2]},
        index=[0, 1, 0],
    )
    result = weighted_groupby_mean(df, "group", "weight")
    assert result["value"].tolist() == [5, 9]
    assert result["weight"].tolist() == [4, 2]
    assert df.index.tolist() == [0, 1, 0]
