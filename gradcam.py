import torch
import cv2
import numpy as np

def grad_cam(model, image, target_layer):
    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, inp, out):
        activations.append(out)

    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    phase_logits, _ = model(image)
    class_idx = phase_logits.argmax()
    phase_logits[0, class_idx].backward()

    grad = gradients[0].mean(dim=[2,3], keepdim=True)
    cam = (grad * activations[0]).sum(dim=1).squeeze()
    cam = cam.cpu().detach().numpy()

    cam = np.maximum(cam, 0)
    cam = cam / cam.max()
    cam = cv2.resize(cam, (224,224))

    return cam
