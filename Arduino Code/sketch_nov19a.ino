int ledPin = 9;

void setup() {
  pinMode(ledPin, OUTPUT);
  digitalWrite(ledPin, LOW);
  Serial.begin(115200);
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');

    if (cmd == "LED_ON") {
      digitalWrite(ledPin, HIGH);
    } else if (cmd == "LED_OFF") {
      digitalWrite(ledPin, LOW);
    }
  }
}