# On Edge (RPi) - simplified
while True:
    packet = read_sensors()
    features = aggregate(packet)      # e.g., rolling mean, delta
    recommendation = tflite_model.predict(features)
    if recommendation == "irrigate":
        open_valve(duration=minutes)
    send_to_cloud(packet, metadata)
    sleep(sampling_interval)

# Cloud training pipeline
- Ingest time-series into timeseries DB (Influx/Timescale)
- Feature engineer windows, lag features, weather forecasts
- Train XGBoost for yield prediction, LSTM for short-term moisture forecasting
- Evaluate; schedule retrain monthly or on new labeled harvest data
- Export distilled model -> convert to TFLite -> OTA to edge
