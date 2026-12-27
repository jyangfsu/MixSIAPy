# Figure C1. Run with Rscript --vanilla reproduction/figure_C1.R (R 4.4+, ragg).
# 195 plants; each crop x planting condition has three posterior mean proportions.
# For a and b, upper bars run from mean to mean + 1 posterior SD.
# For c, numbers show 100*(b-a); shading encodes the absolute difference.
# Native grid for PDF and PNG; identical R coordinate functions for SVG.
suppressPackageStartupMessages(library(grid))
root <- dirname(normalizePath(sub("^--file=","",grep("^--file=",commandArgs(),value=TRUE)[1])))
setwd(root)
out <- "outputs"
dir.create(out, recursive=TRUE, showWarnings=FALSE)
dat <- read.csv("data/C1_source.csv")
sp <- c("Barley","Faba bean","Linseed","Wheat","Pea","Oilseed rape")
tr <- c("Single plant","Monoculture","2-species mixture","3-species mixture")
sl <- c("Shallow","Middle","Deep")
clr <- rep("#161616",3)
fill <- c("#FFFFFF","#A5A5A5","#1A1A1A")
ord <- order(match(dat$crop,sp),match(dat$treatment,tr),match(dat$layer,sl))
dat <- dat[ord,]
check <- expand.grid(layer=sl,treatment=tr,crop=sp,stringsAsFactors=FALSE)
stopifnot(nrow(dat)==72, all(dat[,names(check)]==check),
          abs(sum(dat$n)/3-195)<1e-10,
          max(abs(dat$difference_pp-100*(dat$MixSIAPy_mean-dat$original_MixSIAR_mean))) < 1e-8,
          max(abs(colSums(matrix(dat$difference_pp,3))))<1e-8,
          max(abs(dat$difference_pp))<8)

stopifnot(all(complete.cases(dat)), all(dat$MixSIAPy_sd>0),all(dat$original_MixSIAR_sd>0),
   round(mean(abs(dat$difference_pp)),2)==1.82, round(max(abs(dat$difference_pp)),2)==6.67,
   sum(abs(dat$difference_pp)<5)==71)
M <- matrix(dat$MixSIAPy_mean,nrow=3)
P <- matrix(dat$original_MixSIAR_mean,nrow=3)
stopifnot(max(abs(colSums(M)-1))<1e-8, max(abs(colSums(P)-1))<1e-8,
          sum(apply(M,2,which.max)==apply(P,2,which.max))==23)
W <- 183
H <- 187
width <- 6.97
height <- width*H/W
s <- width * 25.4 / W
mm <- function(x)unit(x*s,"mm")
svgMode <- FALSE
# SVG has a viewBox in drawing units, its dimensions in inches and live, editable text.
emit <- function(...) writeLines(enc2utf8(sprintf(...)), con=con, useBytes=TRUE)
lab <- function(x,y,s,fs=7,b=FALSE,j="centre",angle=0,cl="black"){
 if(svgMode){
   anch <- switch(j,centre="middle",left="start",right="end")
   emit('<text transform="translate(%.5f %.5f) rotate(%g)" dy=".35em" text-anchor="%s" font-family="Arial,Helvetica,sans-serif" font-size="%.5f" font-weight="%s" fill="%s">%s</text>',
       x,y,-angle,anch,fs*W/(72*width),if(b)"bold" else "normal",cl,gsub("&","&amp;",s,fixed=TRUE))
 } else grid.text(s,mm(x),mm(H-y),just=j,rot=angle,gp=gpar(fontsize=fs,fontfamily="Arial",
 fontface=if(b)"bold" else "plain",col=cl))
}
ln <- function(x,y,X,Y,cl="#000000",lw=.72,lt=1){
 if(svgMode) emit('<line x1="%.5f" y1="%.5f" x2="%.5f" y2="%.5f" stroke="%s" stroke-width="%.5f"/>',
                  x,y,X,Y,cl,lw*W/(96*width))
 else grid.segments(mm(x),mm(H-y),mm(X),mm(H-Y),gp=gpar(lwd=lw,col=cl,lty=lt,lineend="butt"))
}
box <- function(x,y,w,h,bg,edge=NA,lw=.45){
 if(svgMode) emit('<rect x="%.5f" y="%.5f" width="%.5f" height="%.5f" fill="%s" stroke="%s" stroke-width="%.5f"/>',
    x,y,w,h,bg,ifelse(is.na(edge),"none",edge),lw*W/(96*width))
 else grid.rect(mm(x),mm(H-y),mm(w),mm(h),just=c("left","top"),gp=gpar(fill=bg,col=edge,lwd=lw,linejoin="mitre"))
}
key <- function(mid,y){
 for(i in 1:3){
   left <- mid+c(-32,-8,14)[i]
   box(left,y-1.1,4.2,2.2,fill[i],clr[i],.66)
   lab(left+5.6,y,sl[i],7,FALSE,"left")
 }
}
# One six-species block, two rows, three columns. Plot all bars from raw means.
block <- function(left,top,pw,ph,gap,kind,axis=TRUE,mode="small"){
 stopifnot(kind %in% 1:2)
 small <- mode=="small"
 ttl <- if(small)7.0 else 8.15
 tk <- if(small)6.0 else 6.7
 pad <- if(small)3.0 else 3.8
 labgap <- if(small)6.8 else 8.1
 for(i in 1:6){
   r <- (i-1)%/%3; c <- (i-1)%%3
   x <- left+c*(pw+gap); y <- top+r*(ph+labgap)
   z <- dat[dat$crop==sp[i],]
   lab(x+.15,y-pad,sp[i],ttl,FALSE,"left")
   tick <- seq(0,1,.25)
   cv <- function(v)y+ph*(1-v)
   yc <- cv(tick)
   ln(x,yc,x+pw,yc,"#DFDFDF",.55)
   if(c==0&&axis){
     lab(x-1.55,yc,sprintf("%.2f",tick),tk,FALSE,"right")
     ln(x-.96,yc,x,yc,lw=.75)
   }
   xg <- x+pw*(.5+0:3)/4
   bw <- pw*.063
   xp <- rep(xg,each=3)+rep(c(-1,0,1)*bw*1.075,4)
   {
     m <- z[[c("original_MixSIAR_mean","MixSIAPy_mean")[kind]]]
     s <- z[[c("original_MixSIAR_sd","MixSIAPy_sd")[kind]]]
     stopifnot(all(m+s<1))
     box(xp-bw/2,cv(m),bw,ph*m,rep(fill,4),rep(clr,4),.54)
     ln(xp,cv(m),xp,cv(m+s),lw=if(small).64 else .76)
     ln(xp-.33*bw,cv(m+s),xp+.33*bw,cv(m+s),lw=if(small).68 else .8)
   }
   ln(x,y,x,y+ph,lw=.84)
   ln(x,y+ph,x+pw,y+ph,lw=.84)
   if(r==1){
     ln(xg,y+ph,xg,y+ph+.9,lw=.64)
     lab(xg+.45,y+ph+1.75,c("Single","Mono","2-sp. mix","3-sp. mix"),tk,FALSE,"right",47)
   }
 }
}
pair <- function(order=c(1L,2L)){
  stopifnot(setequal(order,1:2),length(order)==2)
  titles <- c("MixSIAR (R), Figure 3 in Schmutz & Sch\u00f6b (2023)","MixSIAPy (Python), This study")
  for (p in 1:2){
    x <- c(14,102)[p]
    lab(x,4,paste(c("(a)","(b)")[p],titles[order[p]]),8.19,TRUE,"left")
    block(x,14,24.55,24,2.75,order[p])
  }
  lab(2.8,41.4,"Proportion of water uptake",7.6,FALSE,"centre",90)
  for (x in c(53.5,141.5))lab(x,82,"Diversity",7.6)
}


# Absolute distance from zero is shared across all six facets.
shade <- function(d)gray(.97-.91*pmin(1,abs(d)/8))
signed <- function(d)sub("^-","\u2212",ifelse(abs(d)<.05,"0.0",sprintf("%+.1f",d)))
scale_key <- function(cx,y,w=74,h=2.8){
  steps <- seq(0,8,length.out=256)
  box(cx-w/2+w*(0:255)/256,y-h/2,w/256+.015,h,shade(steps))
  tx <- cx+seq(-w/2,w/2,length.out=5)
  ln(tx,y+h/2,tx,y+h/2+1,lw=.6)
  lab(tx,y+h/2+3.2,c("0","2","4","6","8"),6.5)
  lab(cx,y+h/2+8.0,"Absolute difference (percentage points)",7.4)
}
heat <- function(y,combined=FALSE) {
  lab(14,y,paste0(if(combined)"(c) " else "",
     "Difference in posterior means: MixSIAPy \u2212 MixSIAR"),8.19,TRUE,"left")
  pw <- 52.6; gap <- 4.4; ch <- 6.25; cw <- pw/4
  for(i in 1:6){
    r <- (i-1)%/%3; c <- (i-1)%%3
    x <- 14+c*(pw+gap); top <- y+10+r*(3*ch+6.8)
    lab(x+.15,top-3,sp[i],7.0,FALSE,"left")
    z <- dat[dat$crop==sp[i],]
    xg <- x+cw*(.5+0:3)
    for(j in 1:3){
      dz <- z[z$layer==sl[j],]
      stopifnot(identical(dz$treatment,tr))
      d <- dz$difference_pp
      yc <- top+(j-.5)*ch
      if(c==0)lab(x-1.55,yc,sl[j],6.65,FALSE,"right")
      box(xg-cw/2+.1,yc-ch/2+.1,cw-.2,ch-.2,shade(d))
      lab(xg,yc,signed(d),7.15,cl=ifelse(abs(d)>4.36,"white","black"))
    }
    if(r==1)lab(xg+.45,top+3*ch+1.75,c("Single","Mono","2-sp. mix","3-sp. mix"),
                6.45,FALSE,"right",47)
  }
  lab(97.3,y+67.5,"Diversity",7.6)
  scale_key(97.3,y+74.2)
}

draw <- function(){
  pair(c(1L,2L))
  key(96.5,89)
  heat(99,TRUE)
}
path <- function(suffix) file.path(out,paste0("Figure_C1",suffix))
preview <- "--preview" %in% commandArgs(TRUE)
if(!preview){
  svgMode <- TRUE
  con <- file(path(".svg"),open="wb")
  emit('<?xml version="1.0" encoding="UTF-8"?>')
  emit('<svg xmlns="http://www.w3.org/2000/svg" width="%gin" height="%.8fin" viewBox="0 0 %g %g">',width,height,W,H)
  emit('<title>Crop water uptake: original estimates, MixSIAPy reconstruction and signed differences</title>')
  box(0,0,W,H,"white")
  draw()
  emit('</svg>')
  close(con)
  svgMode <- FALSE
}
for(ext in if(preview) "_preview.png" else c(".pdf",".png")){
  if(ext==".pdf")cairo_pdf(path(ext),width=width,height=height,family="Arial",bg="white")
  if(endsWith(ext,".png"))ragg::agg_png(path(ext),width=width,height=height,units="in",
             res=if(ext=="_preview.png")180 else 600,background="white")
  grid.newpage()
  draw()
  dev.off()
}
cat(sprintf("Comparisons: 72; mean |delta| %.3f pp; maximum |delta| %.3f pp; width %.2f in\n",
  mean(abs(dat$difference_pp)),max(abs(dat$difference_pp)),width))
