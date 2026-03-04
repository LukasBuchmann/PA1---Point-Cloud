import numpy as np
import matplotlib.pyplot as plt
import random

def compute_confusion_matrix(model, dataset, num_classes):
    """
    Given a trained `model` and a tf.data.Dataset yielding (point_clouds, one_hot_labels),
    computes the confusion matrix of true vs. predicted labels.
    
    Args:
      model:          a tf.keras.Model for segmentation, taking point_clouds batches and returning
                      an array of shape (batch_size, Npoints, num_classes) of class‐probabilities.
      dataset:        a tf.data.Dataset batched exactly the same way you did for predict(), i.e.
                      unbatched then .batch(BATCH_SIZE).
      num_classes:    total number of classes K.
    
    Returns:
      cm:             a (K,K) numpy array, where cm[i,j] is the count of points whose true class is i
                      but were predicted as j.
    """
    # 1) run model.predict once over the dataset
    preds = model.predict(dataset, verbose=0)  
    # preds has shape (num_batches, batch_size, Npoints, K)
    # we’ll flatten the first three dims into a single long vector per point
    
    # 2) collect true labels
    true_labels = []
    for _, one_hot in dataset:
        # one_hot: (batch_size, Npoints, K)
        # take argmax over last axis
        t = np.argmax(one_hot.numpy(), axis=-1)    # shape (batch_size, Npoints)
        true_labels.append(t.reshape(-1))
    true_labels = np.concatenate(true_labels, axis=0)  # shape (total_points,)
    
    # 3) collect predicted labels
    # preds might be returned as a single big array of shape (total_batches, batch_size, Npoints, K)
    preds = np.concatenate(preds, axis=0)   # → (total_points, K) if your predict() returned already flattened
    # if not flattened, you may need instead:
    #   preds = preds.reshape(-1, num_classes)
    # but with keras.predict on a batched 3D input you usually get back shape (num_points, K)
    pred_labels = np.argmax(preds, axis=-1).reshape(-1)  # (total_points,)
    
    # 4) build the confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(true_labels, pred_labels):
        cm[t, p] += 1
    
    return cm

def plot_multiple_confusion_matrices(cms, titles, class_names=None,
                                     figsize=(18, 5), cmap="Blues"):
    """
    Builds a figure with three confusion matrices side-by-side, then returns it.

    Args:
        cms: List of three (K, K) numpy arrays (confusion matrices).
        titles: List of three strings, titles for each subplot.
        class_names: Optional list of class names of length K.
        figsize: Overall figure size.
        cmap: Matplotlib colormap for heatmaps.

    Returns:
        fig: Matplotlib Figure
        axes: array of 3 Axes objects
    """
    assert len(cms) == 3, "You must provide exactly 3 confusion matrices."
    assert len(titles) == 3, "You must provide exactly 3 titles."

    K = cms[0].shape[0]
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for i, ax in enumerate(axes):
        cm = cms[i]
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(titles[i])
        ticks = np.arange(K)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names or ticks, rotation=45)
        ax.set_yticklabels(class_names or ticks)
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")

        # Annotate cells
        thresh = cm.max() / 2.0
        for r in range(K):
            for c in range(K):
                ax.text(c, r, format(cm[r, c], "d"),
                        ha="center", va="center",
                        color="white" if cm[r, c] > thresh else "black")

    fig.suptitle("Confusion Matrices", fontsize=18)
    plt.tight_layout()


    return fig

def display_point_cloud_with_labels(point_cloud: np.ndarray,
                                               labels: np.ndarray,
                                               class_colors=None,
                                               ax=None,
                                               elev=20, azim=30):
    """
    Scatter-plot a single point cloud in 3D on the provided Axes, coloring by label.

    If ax is None, a new figure+3D-axes is created. Returns the (fig, ax) tuple.
    """
    if class_colors is None:
        class_colors = {
            0: (1.0, 0.0, 0.0),  # red
            1: (0.0, 1.0, 0.0),  # green
            2: (0.0, 0.0, 1.0),  # blue
        }
    # map labels → colors
    colors = np.array([class_colors.get(int(l), (0.5,0.5,0.5)) for l in labels])

    if ax is None:
        fig = plt.figure(figsize=(8,8))
        ax = fig.add_subplot(projection='3d', elev=elev, azim=azim)
    else:
        fig = ax.figure
        ax.view_init(elev=elev, azim=azim)

    ax.scatter(point_cloud[:,0],
               point_cloud[:,1],
               point_cloud[:,2],
               c=colors,
               s=2,
               depthshade=True)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    return fig, ax


def visualize_random_point_cloud_from_batch(model, batch_no, dataset,
                                                       class_colors=None,
                                                       elev=20, azim=30):
    """
    Selects the Nth batch (1-indexed), picks a random point cloud from it,
    runs model.predict, and then returns a Matplotlib Figure showing it.

    Returns:
        fig: The Matplotlib Figure object (you can plt.show(fig) or embed it).
    """
    # fetch the requested batch
    batch_iter = dataset.skip(batch_no - 1).take(1).as_numpy_iterator()
    point_clouds, _ = next(batch_iter)        # (B, N, 3)
    B, N, _ = point_clouds.shape

    # predict
    preds = model.predict(point_clouds, verbose=0)  # (B, N, C)
    # choose a random sample
    i = random.randrange(B)
    pc = point_clouds[i]                            # (N,3)
    labs = np.argmax(preds[i], axis=-1)             # (N,)

    # build figure but don't show
    fig, ax = display_point_cloud_with_labels(
        pc, labs,
        class_colors=class_colors,
        elev=elev, azim=azim
    )
    return fig

def plot_recall_and_precision(history):
    """Plot the recall and precision for each class."""
    # Display recall of all three classes
    rc1 = history.history["val_recall_class_0"]
    rc2 = history.history["val_recall_class_1"]
    rc3 = history.history["val_recall_class_2"]

    fig_recall_precission, ax = plt.subplots(1, 2, figsize=(20, 10))
    ax[0].plot(rc1, label="Recall Ground Points")
    ax[0].plot(rc2, label="Recall Stemm Points")
    ax[0].plot(rc3, label="Recall Leavy Branches")
    ax[0].set_title("Recall")

    ax[0].set_xlabel("Epochs")
    ax[0].set_ylabel("Recall")
    ax[0].legend()

    # Display precision of all three classes
    pr1 = history.history["val_precision_class_0"]
    pr2 = history.history["val_precision_class_1"]
    pr3 = history.history["val_precision_class_2"]

    ax[1].plot(pr1, label="Precision Ground Points")
    ax[1].plot(pr2, label="Precision Stemm Points")
    ax[1].plot(pr3, label="Precision Leavy Branches")
    ax[1].set_title("Precision")
    ax[1].set_xlabel("Epochs")
    ax[1].set_ylabel("Precision")
    ax[1].legend()
    
    fig_recall_precission.suptitle("Validation Recall and Precision for the tree classes", fontsize=20)
    
    return fig_recall_precission


def plot_loss_and_accuracy(history):
    """Plot the training and validation loss and accuracy."""
    # Get the loss on the training and validation set
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    categorical_accuracy = history.history["categorical_accuracy"]
    val_categorical_accuracy = history.history["val_categorical_accuracy"]

    # Plot the training and validation loss as well as the training and validation accuracy
    fig_loss_and_acc, ax = plt.subplots(1, 2, figsize=(20, 10))
    ax[0].plot(loss, label="Training Loss")
    ax[0].plot(val_loss, label="Validation Loss")
    ax[0].set_title("Loss")
    ax[0].set_xlabel("Epochs")
    ax[0].set_ylabel("Loss")
    ax[0].legend()

    ax[1].plot(categorical_accuracy, label="Training Accuracy")
    ax[1].plot(val_categorical_accuracy, label="Validation Accuracy")
    ax[1].set_title("Accuracy")
    ax[1].set_xlabel("Epochs")
    ax[1].set_ylabel("Accuracy")
    ax[1].legend()
    
    fig_loss_and_acc.suptitle("Training and Validation Loss and Accuracy", fontsize=20)
    
    return fig_loss_and_acc



