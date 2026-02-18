import matplotlib.pyplot as plt

rounds = [0, 1, 2, 3]
loss = [2.29585599899292, 0.6346262693405151, 0.4165417551994324, 0.34342074394226074]
accuracy = [0.12729999423027039, 0.826200008392334, 0.8719000220298767, 0.8988999724388123]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# loss chart
ax1.plot(rounds, loss, marker='o', color='steelblue', linewidth=2)
ax1.set_title('Loss per Round')
ax1.set_xlabel('Round')
ax1.set_ylabel('Loss')
ax1.set_xticks(rounds)
ax1.grid(True)

# accuracy chart
ax2.plot(rounds, accuracy, marker='o', color='green', linewidth=2)
ax2.set_title('Accuracy per Round')
ax2.set_xlabel('Round')
ax2.set_ylabel('Accuracy')
ax2.set_xticks(rounds)
ax2.grid(True)

plt.suptitle('PrivaMed - Federated Learning Results')
plt.tight_layout()
plt.savefig('results.png')
plt.show()
print("Chart saved as results.png")