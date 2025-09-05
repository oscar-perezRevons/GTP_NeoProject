document.addEventListener("DOMContentLoaded", function() {
    document.getElementById("chat-form").addEventListener("submit", function(e){
        e.preventDefault();
        var prompt = document.getElementById("prompt").value;
        var respuestaDiv = document.getElementById("respuesta");
        respuestaDiv.innerText = "Pensando...";
        fetch("/api/chat", {
            method: "POST",
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({prompt: prompt})
        })
        .then(response => response.json())
        .then(data => {
            respuestaDiv.innerText = data.respuesta;
        })
        .catch(() => {
            respuestaDiv.innerText = "Error al obtener respuesta.";
        });
    });
    document.getElementById("nuevo-pregunta").addEventListener("click", function() {
        document.getElementById("prompt").value = "";
        document.getElementById("respuesta").innerText = "";
        document.getElementById("prompt").focus();
    });
});