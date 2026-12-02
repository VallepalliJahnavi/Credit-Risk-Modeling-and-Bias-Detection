from kafka import KafkaConsumer
import json
import psycopg2

consumer = KafkaConsumer(
    'credit_decisions',
    bootstrap_servers='localhost:9092',
    value_deserializer=lambda x: json.loads(x.decode('utf-8'))
)

conn = psycopg2.connect(
    dbname="creditdb",
    user="jahnaviv",
    password="",
    host="localhost",
    port="5432"
)
cursor = conn.cursor()

print("🚀 Kafka Consumer Running...")

for message in consumer:
    data = message.value

    cursor.execute(
        "INSERT INTO decisions (input, score, decision, timestamp) VALUES (%s,%s,%s,NOW())",
        (json.dumps(data["input"]), data["risk_score"], data["decision"])
    )
    conn.commit()

    print("✅ Stored:", data["decision"])