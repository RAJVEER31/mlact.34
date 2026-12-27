import cv2
import numpy as np
from typing import Any, Callable, cast
from vcam import vcam, meshGen  # type: ignore[reportMissingTypeStubs]
import matplotlib.pyplot as plt

plt.figure(figsize=(20, 20))  # type: ignore[reportUnknownMemberType]

img = cv2.imread("minions.jpg")

if img is None:
    raise FileNotFoundError("Could not find minions.jpg")

H, W = img.shape[:2]
c1 = vcam(H=H, W=W)

plane: Any = meshGen(H, W)

plane.Z += 20 * np.exp(
    -0.5 * ((plane.Y * 1.0 / plane.H) / 0.1) ** 2
) / (0.1 * np.sqrt(2 * np.pi))

pts3d = plane.getPlane()
project: Callable[[Any], Any] = cast(Callable[[Any], Any], c1.project)# type: ignore

pts2d: np.ndarray[Any, np.dtype[np.float64]] = np.asarray(
    project(pts3d), dtype=np.float64
)

map_x, map_y = c1.getMaps(pts2d)# type: ignore

out = cv2.remap(
    img,
    map_x,
    map_y,
    interpolation=cv2.INTER_LINEAR
)

plt.subplot(1, 2, 1)  # type: ignore[reportUnknownMemberType]
plt.title("Funny Mirror")# type: ignore
plt.imshow(# type: ignore
    cv2.cvtColor(
        np.hstack((img, out)),
        cv2.COLOR_BGR2RGB
    )
)

#greyscale image:

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
plt.subplot(1, 2, 2)  # type: ignore[reportUnknownMemberType]
plt.title("Funny Mirror (Greyscale)")# type: ignore
plt.imshow(# type: ignore
    cv2.cvtColor(
        np.hstack((gray, cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))),
        cv2.COLOR_BGR2RGB
    )
)

#MORE COLORS!!!!!!!!

hue = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
# num must be an integer with 1 <= num <= 2, not 3
plt.subplot(2, 1, 1)  # type: ignore[reportUnknownMemberType]
plt.title("Funny Mirror (Hue)")# type: ignore
plt.imshow(# type: ignore
    cv2.cvtColor(
        np.hstack((hue, cv2.cvtColor(out, cv2.COLOR_BGR2HSV))),
        cv2.COLOR_BGR2RGB
    )
)

plt.axis("off")# type: ignore
plt.show()# type: ignore
