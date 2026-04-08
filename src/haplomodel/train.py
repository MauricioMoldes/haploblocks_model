def train(model, dataloader, optimizer, loss_fn, device="cpu"):
    model.train()

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        y_pred = model(x)
        loss = loss_fn(y_pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
