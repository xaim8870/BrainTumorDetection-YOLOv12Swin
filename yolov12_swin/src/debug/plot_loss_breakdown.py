import matplotlib.pyplot as plt

def plot_loss_breakdown(logs):
    epochs = list(range(1, len(logs['total']) + 1))
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, logs['total'], label="Total")
    plt.plot(epochs, logs['xy'], label="XY")
    plt.plot(epochs, logs['wh'], label="WH")
    plt.plot(epochs, logs['obj'], label="Obj")
    plt.plot(epochs, logs['noobj'], label="NoObj")
    plt.plot(epochs, logs['cls'], label="Cls")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Component Breakdown")
    plt.grid(True)
    plt.show()
