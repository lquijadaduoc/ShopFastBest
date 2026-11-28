# Datos suministrados para el caso ShopFast

- `events.csv`: archivo original del caso, **885.129 eventos**. Conservado sin transformaciones; útil para repetir el EDA (notebook 01) y el preprocesamiento (notebook 02).
- `events_preprocessed.csv`: **556.690 pares** usuario–producto, **407.283 usuarios**, **53.453 productos**. Se validó que corresponde exactamente a `groupby(user_id, product_id).max()` del score del notebook 02 (`view=1`, `cart=2`, `purchase=3`), excluyendo eventos no válidos.
- `products.csv`: catálogo descriptivo generado desde el archivo original. Para cada producto, conserva la última marca, categoría y precio **no nulos** encontrados en los eventos, sin introducirlos al entrenamiento del SVD. La moneda del precio no se especifica en el dataset; los precios no son precios actuales.

**Importante:** los identificadores `user_id` y `product_id` se deben leer como texto (string). Algunos IDs de usuario son demasiado largos para representarlos con precisión como números JavaScript.
