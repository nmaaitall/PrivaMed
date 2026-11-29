import sys

import flwr as fl

from data import load_client_data
from model import create_model

LOCAL_EPOCHS = 5
BATCH_SIZE = 32


class HospitalClient(fl.client.NumPyClient):

    def __init__(self, client_id, file_path, num_clients):
        self.x_train, self.y_train, self.x_test, self.y_test = load_client_data(
            file_path, client_id, num_clients
        )
        self.model = create_model(input_shape=self.x_train.shape[1])

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(
            self.x_train,
            self.y_train,
            epochs=LOCAL_EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        return self.model.get_weights(), len(self.x_train), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        return loss, len(self.x_test), {"accuracy": accuracy}


if __name__ == "__main__":
    client_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    file_path = sys.argv[2] if len(sys.argv) > 2 else "diabetes.csv"
    num_clients = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=HospitalClient(client_id, file_path, num_clients),
    )
