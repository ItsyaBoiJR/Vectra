# Aviation Engine Digital Twin (PINN)

A robust, production-grade Physics-Informed Digital Twin architecture for Aviation Engine Predictive Maintenance.

This framework combines high-frequency streaming sensor data with a Physics-Informed Neural Network (PINN). The network learns from historical and real-time streaming data, with its loss function strictly constrained by the actual Ordinary Differential Equations (ODEs) governing the engine's thermodynamics.

## Core Features

- **Streaming Data Pipeline (`streaming/`)**: Simulates IoT high-frequency flight sensor telemetry (temperature, vibrations, pressure) using an asynchronous Producer-Consumer model, capable of interfacing with Kafka.
- **Physics Engine (`physics/`)**: Enforces theoretical physics bounds. Implements a core thermodynamic ODE (Newton's Law of Cooling) utilizing PyTorch's `autograd` to analytically compute derivatives ($dT/dt$) against network inputs, bypassing finite-difference inaccuracies.
- **PINN Architecture (`models/`)**: Deep Multi-Layer Perceptron (MLP) built in PyTorch. Features a custom loss function that dynamically balances Data-driven Mean Squared Error (from the sensor stream) with the Physics-based residual boundary loss.
- **Real-Time Dashboard (`visualization/`)**: A live, asynchronous Dash application that plots actual sensor telemetry against the digital twin predictions, operating on a shared, thread-safe global state buffer.
- **Centralized Orchestration (`main.py`)**: Asynchronously manages the producer streams, consumer batching, Dash server daemon, and the high-frequency PyTorch training/inference loop.

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone git@github.com:ItsyaBoiJR/Vectra.git
   cd Vectra/gold_digital_twin
   ```

2. **Initialize the Environment:**
   Run the provided setup script to create a virtual environment and install dependencies:
   ```bash
   bash setup_env.sh
   ```

3. **Activate Environment:**
   - **Linux/Mac:** `source venv/bin/activate`
   - **Windows:** `venv\Scripts\activate`

## Running the Digital Twin

The entire application can be run directly from the orchestrator:

```bash
python main.py
```

Once initialized, open your browser to [http://127.0.0.1:8050](http://127.0.0.1:8050) to view the real-time visualization dashboard tracking the Engine's Temperature, Vibration, and the PINN loss convergence.

## Architecture Diagram & Flow

1. `streaming/producer.py` -> Pushes synthesized or hardware telemetry to Kafka (or internal buffer).
2. `streaming/consumer.py` -> Pulls data, constructs batches.
3. `main.py` -> Feeds batches to `DigitalTwinPINN`.
4. `models/custom_loss.py` -> Computes MSE + `physics/kinematics.py` residuals.
5. Backpropagation updates weights.
6. Predictions and actuals are piped to `visualization/dashboard.py` for live UI rendering.
