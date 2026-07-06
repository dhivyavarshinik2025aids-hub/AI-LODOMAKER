from django.db import models

class GeneratedLogo(models.Model):
    brand_name = models.CharField(max_length=100)
    product_type = models.CharField(max_length=100)
    image_url = models.URLField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.brand_name
