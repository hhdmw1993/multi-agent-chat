FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html /usr/share/nginx/html/index.html
COPY *.css *.js /usr/share/nginx/html/
COPY locales /usr/share/nginx/html/locales

EXPOSE 80
