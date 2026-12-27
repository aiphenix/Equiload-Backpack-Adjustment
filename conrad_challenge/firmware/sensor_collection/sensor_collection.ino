#include <Wire.h>
#include <math.h>

const int MPU_ADDR = 0x68;
const int RIGHT_FSR = 32;
const int LEFT_FSR = 33;

const float ACCEL_SCALE = 16384.0;
const float GYRO_SCALE = 131.0;
const float ALPHA = 0.96;

float roll = 0.0;
float pitch = 0.0;

unsigned long lastMicros = 0;
unsigned long windowStart = 0;
bool initialized = false;

float sumLeft = 0;
float sumRight = 0;
float sumRoll = 0;
float sumPitch = 0;
int sampleCount = 0;

int16_t readInt16() {
  return (int16_t)((Wire.read() << 8) | Wire.read());
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);

  if (Wire.endTransmission(true) != 0) {
    Serial.println("ERROR: IMU not found");
  }

  analogReadResolution(12);
  pinMode(LEFT_FSR, INPUT);
  pinMode(RIGHT_FSR, INPUT);

  windowStart = millis();
}

void loop() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);

  if (Wire.endTransmission(false) != 0) {
    delay(20);
    return;
  }

  if (Wire.requestFrom(MPU_ADDR, 14, true) != 14) {
    delay(20);
    return;
  }

  int16_t rawAx = readInt16();
  int16_t rawAy = readInt16();
  int16_t rawAz = readInt16();

  readInt16();  // Skip temperature

  int16_t rawGx = readInt16();
  int16_t rawGy = readInt16();
  int16_t rawGz = readInt16();

  unsigned long now = micros();
  float dt = (now - lastMicros) / 1000000.0;
  lastMicros = now;

  float ax = rawAx / ACCEL_SCALE;
  float ay = rawAy / ACCEL_SCALE;
  float az = rawAz / ACCEL_SCALE;

  float gx = rawGx / GYRO_SCALE;
  float gy = rawGy / GYRO_SCALE;

  float accelRoll = atan2(ay, az) * RAD_TO_DEG;
  float accelPitch =
      atan2(-ax, sqrt(ay * ay + az * az)) * RAD_TO_DEG;

  if (!initialized || dt > 0.5) {
    roll = accelRoll;
    pitch = accelPitch;
    initialized = true;
  } else {
    roll = ALPHA * (roll + gx * dt)
         + (1.0 - ALPHA) * accelRoll;

    pitch = ALPHA * (pitch + gy * dt)
          + (1.0 - ALPHA) * accelPitch;
  }

  sumLeft += analogRead(LEFT_FSR);
  sumRight += analogRead(RIGHT_FSR);
  sumRoll += roll;
  sumPitch += pitch;
  sampleCount++;

  if (millis() - windowStart >= 10000 &&
      sampleCount > 0) {

    Serial.print("DATA,");
    Serial.print(sumLeft / sampleCount, 2);
    Serial.print(",");
    Serial.print(sumRight / sampleCount, 2);
    Serial.print(",");
    Serial.print(sumRoll / sampleCount, 3);
    Serial.print(",");
    Serial.print(sumPitch / sampleCount, 3);
    Serial.print(",");
    Serial.println(sampleCount);

    sumLeft = 0;
    sumRight = 0;
    sumRoll = 0;
    sumPitch = 0;
    sampleCount = 0;
    windowStart = millis();
  }

  delay(20);
}