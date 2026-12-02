from kafka import KafkaProducer
import json, time

p = KafkaProducer(bootstrap_servers='localhost:9092',
                  value_serializer=lambda v: json.dumps(v).encode())

while True:
    p.send("credit", {"NETMONTHLYINCOME":3000,"CC_utilization":0.8})
    time.sleep(1)