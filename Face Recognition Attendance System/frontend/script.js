async function action(type){

document.getElementById("output").innerHTML =
"Running " + type + "...";

const routes = {

collect:"http://127.0.0.1:5000/collect",
train:"http://127.0.0.1:5000/train",
attendance:"http://127.0.0.1:5000/attendance",
recognize:"http://127.0.0.1:5000/recognize",
export:"http://127.0.0.1:5000/export"

};

try{

let response = await fetch(routes[type]);

let data = await response.json();

if(data.success){

document.getElementById("output").innerHTML =
type + " started successfully";

}else{

document.getElementById("output").innerHTML =
"Failed to start";

}

}catch(error){

document.getElementById("output").innerHTML =
error;

}

}