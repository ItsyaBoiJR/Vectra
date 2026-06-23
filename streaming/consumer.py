import json
import logging
import os
import threading
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv

try:
    from kafka import KafkaConsumer
    from kafka.errors import KafkaError
except ImportError:
    KafkaConsumer = None
    KafkaError = Exception

load_dotenv()

logger = logging.getLogger(__name__)

class SensorConsumer:
    """
    Ingests and batches streaming data from the message broker 
    for the Physics-Informed Neural Network model.
    """
    def __init__(self, use_kafka: bool = True):
        self.use_kafka = use_kafka
        self.topic = os.getenv("KAFKA_TOPIC_SENSORS", "engine_sensors")
        bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
        
        self.consumer = None
        self._data_buffer: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        if self.use_kafka and KafkaConsumer:
            try:
                self.consumer = KafkaConsumer(
                    self.topic,
                    bootstrap_servers=bootstrap_servers,
                    auto_offset_reset='latest',
                    enable_auto_commit=True,
                    group_id='pinn_group',
                    value_deserializer=lambda m: json.loads(m.decode('utf-8'))
                )
                logger.info(f"Connected Consumer to Kafka topic '{self.topic}'")
            except Exception as e:
                logger.error(f"Failed to connect Consumer to Kafka: {e}. Running in standalone mode.")
                self.use_kafka = False
        else:
            logger.info("Consumer starting in standalone/mock mode (no Kafka).")

    def _consume_loop(self):
        """Background thread loop for continuous consumption."""
        if not self.use_kafka or not self.consumer:
            return
            
        try:
            for message in self.consumer:
                if not self._running:
                    break
                
                with self._lock:
                    self._data_buffer.append(message.value)
                    
                # Optional: limit buffer size to prevent memory leaks if not consumed fast enough
                if len(self._data_buffer) > 10000:
                    with self._lock:
                        self._data_buffer = self._data_buffer[-5000:]
                        
        except Exception as e:
            logger.error(f"Consumer loop error: {e}")
            
    def start(self):
        """Starts the consumer background thread."""
        self._running = True
        if self.use_kafka and self.consumer:
            self._thread = threading.Thread(target=self._consume_loop, daemon=True)
            self._thread.start()
            logger.info("Started Kafka consumer thread.")

    def stop(self):
        """Stops the consumer thread gracefully."""
        self._running = False
        if self.use_kafka and self.consumer:
            try:
                self.consumer.close()
            except Exception as e:
                logger.error(f"Error closing consumer: {e}")
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.info("Consumer stopped.")

    def get_batch(self, batch_size: int = None, clear: bool = True) -> List[Dict[str, Any]]:
        """
        Retrieves a batch of streaming data.
        
        Args:
            batch_size: Max number of records to retrieve. If None, retrieves all.
            clear: Whether to clear the retrieved records from the buffer.
            
        Returns:
            List of sensor reading dictionaries.
        """
        with self._lock:
            if not self._data_buffer:
                return []
                
            if batch_size is None or batch_size >= len(self._data_buffer):
                batch = list(self._data_buffer)
                if clear:
                    self._data_buffer.clear()
            else:
                batch = self._data_buffer[:batch_size]
                if clear:
                    self._data_buffer = self._data_buffer[batch_size:]
                    
            return batch
