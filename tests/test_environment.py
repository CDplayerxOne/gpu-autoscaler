import plotly.graph_objects as go


def test_plotly_trace():
    figure = go.Figure(go.Scatter(x=[0, 1], y=[2, 4]))
    assert list(figure.data[0].y) == [2, 4]


def test_simulation_and_parquet(tmp_path):
    import numpy as np
    import pandas as pd
    import simpy
    from sklearn.linear_model import LinearRegression

    env = simpy.Environment()
    env.run(until=3)
    frame = pd.DataFrame({"minute": np.arange(env.now), "requests": [2, 4, 6]})
    path = tmp_path / "trace.parquet"
    frame.to_parquet(path, engine="pyarrow")
    loaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(loaded, frame)
    model = LinearRegression().fit(loaded[["minute"]], loaded["requests"])
    np.testing.assert_allclose(model.predict(pd.DataFrame({"minute": [3]})), [8])
