#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>

ESP8266WebServer server(80);

int radarDistance = 200;

String webpage() {
  return R"====(
<!DOCTYPE html>
<html>
<head>
<title>Radar Simulator</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: Arial; text-align:center; margin-top:40px; }
input[type=range] { width:80%; }
</style>
</head>
<body>
<h2>Radar Distance (cm)</h2>
<h3><span id="val">200</span> cm</h3>
<input type="range" min="0" max="400" value="200" id="slider">
<script>
var s = document.getElementById("slider");
var v = document.getElementById("val");
s.oninput = function() {
  v.innerHTML = this.value;
  fetch("/set?d=" + this.value);
}
</script>
</body>
</html>
)====";
}

void handleRoot() {
  server.send(200, "text/html", webpage());
}

void handleSet() {
  if (server.hasArg("d")) {
    radarDistance = server.arg("d").toInt();
    Serial.println(radarDistance);
  }
  server.send(200, "text/plain", "OK");
}

void handleGet() {
  server.send(200, "text/plain", String(radarDistance));
}

void setup() {
  Serial.begin(115200);

  const char* ssid = "ESP32-CAM-NET";
  const char* password = "esp32pass";

  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nConnected!");
  Serial.print("ESP8266 IP: ");
  Serial.println(WiFi.localIP());

  server.on("/", handleRoot);
  server.on("/set", handleSet);
  server.on("/get", handleGet);
  server.begin();
}

void loop() {
  server.handleClient();
}