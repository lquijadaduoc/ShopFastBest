"""Worker consumidor de eventos de recomendación desde Kafka."""
import json
import os
import time
from kafka import KafkaConsumer

KAFKA_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "recommendation-events")


def main():
    print(f"Conectando consumidor a {KAFKA_SERVERS} (tópico: {KAFKA_TOPIC})...", flush=True)
    while True:
        try:
            consumer = KafkaConsumer(
                KAFKA_TOPIC,
                bootstrap_servers=KAFKA_SERVERS,
                group_id="shopfast-analytics-group",
                auto_offset_reset="earliest",
                value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            )
            break
        except Exception as exc:
            print(f"Esperando a Kafka ({exc})...", flush=True)
            time.sleep(3)

    print("Worker activo y escuchando eventos.", flush=True)
    for message in consumer:
        event = message.value
        print(
            f"[EVENTO] offset={message.offset} | user={event.get('user_id')} | "
            f"top_n={event.get('top_n')} | ts={event.get('timestamp_utc')}",
            flush=True,
        )


if __name__ == "__main__":
    main()