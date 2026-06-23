import json
import logging
import time
import os
import random
from typing import Dict, Any

from dotenv import load_dotenv
import numpy as np

try:
    from kafka import KafkaProducer
    from kafka.errors import KafkaError
except ImportError:
    logging.warning("kafka-python not installed. Run `pip install kafka-python`.")
    KafkaProducer = None
    KafkaError = Exception

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

class SensorProducer:
    """
    Simulates high-frequency IoT flight sensor data (temp, vibration) and 
    streams it to a message broker.
    """
    def __init__(self, use_kafka: bool = True):
        self.use_kafka = use_kafka
        self.topic = os.getenv("KAFKA_TOPIC_SENSORS", "engine_sensors")
        bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
        
        self.producer = None
        if self.use_kafka and KafkaProducer:
            try:
                self.producer = KafkaProducer(
                    bootstrap_servers=bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                    retries=3
                )
                logger.info(f"Connected to Kafka broker at {bootstrap_servers}")
            except Exception as e:
                logger.error(f"Failed to connect to Kafka: {e}. Falling back to console logging.")
                self.use_kafka = False
        else:
            logger.info("Kafka integration disabled or unavailable. Using console logging.")

    def generate_sensor_data(self, time_step: float) -> Dict[str, Any]:
        """
        Generates simulated physical sensor readings with noise.
        
        Args:
            time_step: Current simulation time.
            
        Returns:
            Dictionary containing sensor readings.
        """
        # Simulate base thermodynamics (e.g., periodic heating/cooling cycle)
        base_temp = 800.0 + 200.0 * np.sin(0.1 * time_step)
        
        # Simulate vibrations (complex harmonics + noise)
        base_vib = 5.0 + 2.0 * np.sin(0.5 * time_step) + 1.0 * np.cos(1.2 * time_step)
        
        # Add high-frequency noise
        temp_noise = random.gauss(0, 5.0)
        vib_noise = random.gauss(0, 0.5)
        
        return {
            "timestamp": time.time(),
            "simulation_time": time_step,
            "temperature_c": base_temp + temp_noise,
            "vibration_g": max(0.0, base_vib + vib_noise),
            "pressure_psi": 300.0 + random.gauss(0, 2.0)
        }

    def start_streaming(self, hz: int = 10, max_duration: int = None):
        """
        Starts the data generation and streaming loop.
        
        Args:
            hz: Frequency of data generation in Hertz.
            max_duration: Maximum duration to run in seconds. Infinite if None.
        """
        sleep_time = 1.0 / hz
        start_time = time.time()
        sim_time = 0.0
        
        logger.info(f"Starting sensor stream at {hz} Hz...")
        
        try:
            while True:
                if max_duration and (time.time() - start_time) > max_duration:
                    break
                    
                data = self.generate_sensor_data(sim_time)
                
                if self.use_kafka and self.producer:
                    try:
                        future = self.producer.send(self.topic, value=data)
                        # Optionally wait for message to be sent
                        # future.get(timeout=1)
                    except Exception as e:
                        logger.error(f"Error sending to Kafka: {e}")
                else:
                    logger.debug(f"Simulated Data: {data}")
                
                sim_time += sleep_time
                time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            logger.info("Streaming interrupted by user.")
        finally:
            if self.producer:
                self.producer.flush()
                self.producer.close()
            logger.info("Streaming stopped.")

if __name__ == "__main__":
    producer = SensorProducer(use_kafka=True)
    # Run at 50Hz for testing
    producer.start_streaming(hz=50)
