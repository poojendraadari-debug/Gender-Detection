async function predictGender() {

    const name = document.getElementById('nameInput').value;

    const resultDiv = document.getElementById('result');

    if(name === '') {
        resultDiv.innerHTML = 'Please enter a name';
        return;
    }

    const response = await fetch('/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ name: name })
    });
    const data = await response.json();

    if(data.error) {
        resultDiv.innerHTML = 'Error occurred';
    }
    else {
        resultDiv.innerHTML = `
            Prediction: ${data.prediction}<br>
            Confidence: ${data.confidence}%
        `;
    }
}