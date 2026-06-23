import os
import time
import threading
import logging
import torch
import torch.optim as optim
from dotenv import load_dotenv

# Import project modules
from streaming.producer import SensorProducer
from streaming.consumer import SensorConsumer
from physics.kinematics import EnginePhysics
from models.pinn import DigitalTwinPINN
from models.custom_loss import PINNLoss
from visualization.dashboard import run_dashboard, update_dashboard_state

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

def run_producer_thread():
    """Runs the sensor producer in a background thread for a standalone demo."""
    # Attempt to use Kafka, but fallback to mocked stream if not available
    producer = SensorProducer(use_kafka=True)
    # Stream data at 10 Hz
    producer.start_streaming(hz=10)

def main():
    logger.info("Initializing Aviation Engine Digital Twin (PINN)...")
    
    # 1. Start Producer in background (Simulates external IoT sensors)
    producer_thread = threading.Thread(target=run_producer_thread, daemon=True)
    producer_thread.start()
    
    # 2. Start Consumer
    consumer = SensorConsumer(use_kafka=True)
    consumer.start()
    
    # 3. Initialize Model, Physics, and Optimizer
    pinn_model = DigitalTwinPINN()
    physics_model = EnginePhysics(k=0.05, t_env=20.0, q_source=50.0)
    criterion = PINNLoss(physics_model=physics_model, physics_weight=0.5)
    
    learning_rate = float(os.getenv("LEARNING_RATE", "0.001"))
    optimizer = optim.Adam(pinn_model.parameters(), lr=learning_rate)
    
    # 4. Start Dashboard in background
    dash_host = os.getenv("DASH_HOST", "127.0.0.1")
    dash_port = int(os.getenv("DASH_PORT", "8050"))
    dashboard_thread = threading.Thread(
        target=run_dashboard, 
        kwargs={'host': dash_host, 'port': dash_port},
        daemon=True
    )
    dashboard_thread.start()
    
    # Give threads a moment to initialize
    time.sleep(2.0)
    logger.info("Starting real-time training and inference loop...")
    
    # 5. Main Loop
    try:
        while True:
            # Fetch batch of data from streaming consumer
            batch = consumer.get_batch(batch_size=32)
            
            if not batch:
                time.sleep(0.1)
                continue
                
            # Prepare tensors
            # Expected schema: timestamp, simulation_time, temperature_c, vibration_g, pressure_psi
            t_data = [[d['simulation_time']] for d in batch]
            y_data = [[d['temperature_c'], d['vibration_g'], d['pressure_psi']] for d in batch]
            
            t_tensor = torch.tensor(t_data, dtype=torch.float32)
            y_true_tensor = torch.tensor(y_data, dtype=torch.float32)
            
            # Forward pass
            optimizer.zero_grad()
            y_pred_tensor = pinn_model(t_tensor)
            
            # Compute Data + Physics loss
            loss = criterion(t_tensor, y_pred_tensor, y_true_tensor)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Extract latest prediction for visualization
            latest_t = t_data[-1][0]
            latest_y_true = y_data[-1]
            latest_y_pred = y_pred_tensor[-1].detach().numpy()
            loss_val = loss.item()
            
            # Update global state for Dashboard
            update_dashboard_state(
                t=latest_t,
                t_act=latest_y_true[0],
                t_pred=latest_y_pred[0],
                v_act=latest_y_true[1],
                v_pred=latest_y_pred[1],
                p_act=latest_y_true[2],
                p_pred=latest_y_pred[2],
                loss_val=loss_val
            )
            
            # Log periodically
            if int(latest_t * 10) % 50 == 0:  # Every ~5 seconds at 10Hz
                logger.info(f"Sim Time: {latest_t:.1f}s | Loss: {loss_val:.4f} | "
                            f"Temp Act: {latest_y_true[0]:.1f} Pred: {latest_y_pred[0]:.1f}")
                
    except KeyboardInterrupt:
        logger.info("Shutting down Digital Twin...")
    finally:
        consumer.stop()
        logger.info("Shutdown complete.")

if __name__ == "__main__":
    main()
